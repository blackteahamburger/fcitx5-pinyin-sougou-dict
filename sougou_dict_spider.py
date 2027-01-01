"""Download Sougou dictionaries by category.

Use a context manager to wait for downloads, then check for failed tasks.

Example:
    with SougouDictSpider() as spider:
        spider.download_dicts()
    spider.raise_for_exceptions()
"""

import itertools
import logging
import os
import threading
from collections import deque
from concurrent.futures import Executor, Future
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Any, Self, override
from urllib.parse import urljoin, urlsplit
lazy from collections.abc import Callable, Iterable
lazy from types import TracebackType

import requests
lazy import tenacity
lazy from bs4 import BeautifulSoup, Tag
lazy from typeguard import check_type

log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())


class EmptyResponseError(requests.RequestException):
    """The server returned an empty response body."""


class _ThreadPoolExecutor(Executor):
    """A thread pool that lets workers submit more tasks while shutdown waits.

    Attributes:
        DEFAULT_CONCURRENT_DOWNLOADS: Default number of worker threads.
    """

    DEFAULT_CONCURRENT_DOWNLOADS = min(20, (os.process_cpu_count() or 1) + 4)

    def __init__(self, max_workers: int | None = None) -> None:
        """Start the worker threads.

        Args:
            max_workers: Number of threads, or None for the default.

        Raises:
            ValueError: If max_workers is less than one.
        """
        super().__init__()
        if max_workers is None:
            max_workers = self.DEFAULT_CONCURRENT_DOWNLOADS
        if max_workers <= 0:
            msg = "max_workers must be greater than 0"
            raise ValueError(msg)
        self._max_workers = max_workers
        self._task_queue: Queue[
            tuple[
                Callable[..., object],
                tuple[object, ...],
                dict[str, object],
                Future[Any],
            ]
            | None
        ] = Queue()
        for _ in range(self._max_workers):
            Thread(target=self._executor, daemon=True).start()

    @override
    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Signal the workers to stop.

        Args:
            wait: If True, let all tasks, including those submitted by other
                tasks, finish before signaling the workers.
            cancel_futures: Only False is supported.

        Raises:
            NotImplementedError: If cancel_futures is True.
        """
        if cancel_futures:
            raise NotImplementedError
        if wait:
            # A worker that took the last item can still enqueue more tasks.
            self._task_queue.join()
        for _ in range(self._max_workers):
            self._task_queue.put(None)
            if wait:
                self._task_queue.join()

    @override
    def submit[**P, T](
        self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[T]:
        """Return a future for the queued call to fn."""
        future: Future[T] = Future()
        self._task_queue.put((fn, args, kwargs, future))
        return future

    def _executor(self) -> None:
        """Run queued tasks until a shutdown marker arrives."""
        while True:
            task = self._task_queue.get()
            if task is None:
                self._task_queue.task_done()
                return
            fn, args, kwargs, future = task
            try:
                if not future.set_running_or_notify_cancel():
                    continue
                result = fn(*args, **kwargs)
            except BaseException as exc:  # ruff: ignore[catch-exception-or-base-exception]
                future.set_exception(exc)
            else:
                future.set_result(result)
            finally:
                self._task_queue.task_done()


class SougouDictSpider:
    """A concurrent downloader for Sougou dictionaries.

    Five workers fetch HTML pages independently of the configured number
    of dictionary download threads.

    Attributes:
        ORIGIN: Base URL for the Sougou dictionary site.
        DEFAULT_SAVE_PATH: Path to the root directory for downloads.
        DEFAULT_EXCLUDE_LIST: A frozenset of dictionary IDs to skip by default.
        DEFAULT_CONCURRENT_DOWNLOADS: Default number of dictionary download threads.
        DEFAULT_MAX_RETRIES: Default number of retries after the first
            attempt for each HTTP request.
        DEFAULT_TIMEOUT: Default (connect, read) timeouts in seconds.
        DEFAULT_FORCE: Whether to overwrite existing files by default.
    """

    ORIGIN = "https://pinyin.sogou.com"

    DEFAULT_SAVE_PATH = Path("sougou_dict")
    DEFAULT_EXCLUDE_LIST = frozenset(("2775", "15946", "176476"))
    DEFAULT_CONCURRENT_DOWNLOADS = _ThreadPoolExecutor.DEFAULT_CONCURRENT_DOWNLOADS
    DEFAULT_MAX_RETRIES = 7
    DEFAULT_TIMEOUT = (10.0, 60.0)
    DEFAULT_FORCE = False

    def __init__(
        self,
        categories: Iterable[str] | None = None,
        save_path: Path | None = None,
        exclude_list: Iterable[str] | None = None,
        concurrent_downloads: int | None = None,
        max_retries: int | None = None,
        timeout: float | tuple[float, float] | None = None,
        *,
        force: bool | None = None,
    ) -> None:
        """Configure the spider and start its worker threads.

        Where allowed, None selects the corresponding class default unless
        otherwise noted.

        Args:
            categories: Category IDs to download. None selects all listed
                categories plus category 0 (uncategorized dictionaries).
                An empty iterable selects none.
            save_path: Directory under which to create category folders.
            exclude_list: Dictionary IDs to skip in all categories. An
                explicit iterable replaces the default exclusions.
            concurrent_downloads: Number of dictionary download threads. None
                uses the worker pool's default. Values below one raise ValueError.
            max_retries: Maximum retries per HTTP request after the first
                attempt. Zero disables retries.
            timeout: A single timeout in seconds for both connection and
                read operations, or a (connect, read) pair in seconds.
            force: If True, download files even when they already exist.
        """
        super().__init__()
        self._categories = frozenset(categories) if categories is not None else None
        self._save_path = save_path or self.DEFAULT_SAVE_PATH
        self._exclude_list = (
            frozenset(exclude_list)
            if exclude_list is not None
            else self.DEFAULT_EXCLUDE_LIST
        )
        self._max_retries = (
            self.DEFAULT_MAX_RETRIES if max_retries is None else max_retries
        )
        self._timeout = self.DEFAULT_TIMEOUT if timeout is None else timeout
        self._force = self.DEFAULT_FORCE if force is None else force
        self._count = 0
        self._thread_local = threading.local()
        self._sessions: list[requests.Session] = []
        # Separate pools keep dictionary downloads running during HTML retry delays.
        self._download_executor = _ThreadPoolExecutor(concurrent_downloads)
        self._html_executor = _ThreadPoolExecutor(max_workers=5)
        self._lock = threading.Lock()
        self._exceptions: list[BaseException] = []
        self._shutdown = False

    def _record_exception[T](self, future: Future[T]) -> None:
        """Collect a failed task's exception for raise_for_exceptions()."""
        exception = future.exception()
        if exception is not None:
            with self._lock:
                self._exceptions.append(exception)

    def _submit[**P, T](
        self,
        executor: Executor,
        fn: Callable[P, T],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> None:
        """Queue a background call and record any failure on completion."""
        executor.submit(fn, *args, **kwargs).add_done_callback(self._record_exception)

    def _get_session(self) -> requests.Session:
        """Return the current thread's session, creating it on first use."""
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            # Track each session so shutdown() can close it after its worker exits.
            with self._lock:
                self._sessions.append(session)
            self._thread_local.session = session
        return session

    def _download_html(self, url: str) -> requests.Response:
        """Fetch a page or dictionary, retrying request errors and empty responses.

        Args:
            url: URL of the page or dictionary.

        Returns:
            The HTTP response with a nonempty body.

        Raises:
            tenacity.RetryError: If all attempts fail with a request error.
        """

        @tenacity.retry(
            stop=tenacity.stop_after_attempt(self._max_retries + 1),
            wait=tenacity.wait_exponential_jitter(max=60, jitter=1),
            # Sogou sometimes returns a temporary 404 for a valid category page.
            retry=tenacity.retry_if_exception_type(requests.RequestException),
            before_sleep=tenacity.before_sleep_log(log, logging.WARNING),
        )
        def _attempt() -> requests.Response:
            response = self._get_session().get(url, timeout=self._timeout)
            response.raise_for_status()
            if not response.content:
                msg = f"Empty content for {url}"
                raise EmptyResponseError(msg, response=response)
            return response

        try:
            return _attempt()
        except tenacity.RetryError:
            log.exception("Failed to download %s", url)
            raise

    def _download(self, name: str, url: str, category_path: Path) -> None:
        """Save one dictionary, counting both downloads and existing files."""
        file_path = category_path / name
        if not self._force and file_path.is_file():
            with self._lock:
                self._count += 1
            log.warning("%s already exists, skipping...", file_path)
            return
        try:
            file_path.write_bytes(self._download_html(url).content)
        except Exception as e:
            if isinstance(e, OSError):
                log.exception("Failed to save to %s", file_path)
            raise
        else:
            with self._lock:
                self._count += 1
            log.info("%s downloaded successfully.", name)

    @staticmethod
    def _sanitize(raw: str) -> str:
        """Return a name with reserved filename characters replaced by '-'."""
        return raw.translate(
            str.maketrans({
                "<": "-",
                ">": "-",
                ":": "-",
                '"': "-",
                "/": "-",
                "\\": "-",
                "|": "-",
                "?": "-",
                "*": "-",
            })
        )

    def _submit_dictionaries(
        self,
        response: requests.Response,
        category_path: Path,
        *,
        entry_selector: str,
        title_selector: str,
        download_selector: str,
    ) -> None:
        """Queue dictionaries from a page, skipping excluded IDs."""
        for entry in BeautifulSoup(response.text, "lxml").css.iselect(entry_selector):
            title = check_type(entry.select_one(title_selector), Tag)
            dict_id = (
                urlsplit(check_type(title.get("href"), str))
                .path.rstrip("/")
                .rpartition("/")[-1]
            )
            if dict_id in self._exclude_list:
                continue
            self._submit(
                self._download_executor,
                self._download,
                f"{self._sanitize(title.get_text())}_{dict_id}.scel",
                urljoin(
                    response.url,
                    check_type(
                        check_type(entry.select_one(download_selector), Tag).get(
                            "href"
                        ),
                        str,
                    ),
                ),
                category_path,
            )

    def _download_page(self, page_url: str, category_path: Path) -> None:
        """Fetch one category page and queue its dictionaries."""
        self._submit_dictionaries(
            self._download_html(page_url),
            category_path,
            entry_selector="div.dict_detail_block",
            title_selector="div.detail_title a",
            download_selector="div.dict_dl_btn a",
        )

    def _download_category(
        self, category: str, *, sub_of_category_167: bool = False
    ) -> None:
        """Schedule downloads for a category.

        Args:
            category: Category ID, including the special IDs 0 and 167.
            sub_of_category_167: Save city dictionaries in the shared
                category 167 directory.
        """
        if category == "0":
            self._download_category_0()
            return
        if category == "167":
            self._download_category_167()
            return
        category_url = f"{self.ORIGIN}/dict/cate/index/{category}"
        soup = BeautifulSoup(self._download_html(category_url).text, "lxml")
        if not sub_of_category_167:
            category_path = self._save_path / self._sanitize(
                check_type(soup.title, Tag).get_text(strip=True).partition("_")[0]
                + f"_{category}"
            )
            category_path.mkdir(exist_ok=True)
        else:
            category_path = self._save_path / "城市信息大全_167"
        try:
            # Treat the penultimate link as the last numbered page.
            page_n = (
                int(
                    deque(soup.css.iselect("div#dict_page_list a"), maxlen=2)[
                        -2
                    ].get_text(strip=True)
                )
                + 1
            )
        except IndexError, ValueError:
            # Fetch page 1 even if pagination is missing or malformed.
            page_n = 2
        for page in range(1, page_n):
            self._submit(
                self._html_executor,
                self._download_page,
                f"{category_url}/default/{page}",
                category_path,
            )

    def _download_category_167(self) -> None:
        """Queue all city subcategories listed on the category 180 page."""
        (self._save_path / "城市信息大全_167").mkdir(exist_ok=True)
        for category_td in BeautifulSoup(
            self._download_html(f"{self.ORIGIN}/dict/cate/index/180").text, "lxml"
        ).css.iselect("div.citylistcate"):
            self._submit(
                self._html_executor,
                self._download_category,
                check_type(check_type(category_td.a, Tag).get("href"), str).rpartition(
                    "/"
                )[-1],
                sub_of_category_167=True,
            )

    def _download_category_0(self) -> None:
        """Queue dictionary 4 and its recommendations, filtering each by ID."""
        # We still need the recommendations on this page when ID 4 is excluded.
        response = self._download_html(f"{self.ORIGIN}/dict/detail/index/4")
        category_path = self._save_path / "未分类_0"
        category_path.mkdir(exist_ok=True)
        if "4" not in self._exclude_list:
            self._submit(
                self._download_executor,
                self._download,
                "网络流行新词_4.scel",
                f"{self.ORIGIN}/d/dict/download_cell.php?id=4&name=网络流行新词",
                category_path,
            )
        self._submit_dictionaries(
            response,
            category_path,
            entry_selector="div.rcmd_dict",
            title_selector="div.rcmd_dict_title a",
            download_selector="div.rcmd_dict_dl_btn a",
        )

    def _download_category_list(self) -> frozenset[str]:
        """Return the selected IDs or discover all categories and include 0."""
        if self._categories is not None:
            return self._categories
        return frozenset(
            itertools.chain(
                "0",
                (
                    check_type(check_type(category.a, Tag).get("href"), str)
                    .partition("?")[0]
                    .rpartition("/")[-1]
                    for category in BeautifulSoup(
                        self._html_executor
                        .submit(self._download_html, f"{self.ORIGIN}/dict/")
                        .result()
                        .text,
                        "lxml",
                    ).css.iselect("div.dict_category_list_title")
                ),
            )
        )

    def download_dicts(self) -> None:
        """Schedule dictionary downloads without waiting for them to finish.

        Creating the output directory can raise OSError. When the categories
        argument is None, this call first waits for the list of categories.
        If all attempts to fetch that list fail, it raises tenacity.RetryError.

        Call shutdown() or leave the context manager to wait for downloads,
        then call raise_for_exceptions() to check for background failures.

        Raises:
            RuntimeError: If the spider has been shut down.
        """
        if self._shutdown:
            msg = "Cannot download dictionaries after shutdown."
            raise RuntimeError(msg)
        self._save_path.mkdir(parents=True, exist_ok=True)
        for category in self._download_category_list():
            self._submit(self._html_executor, self._download_category, category)

    def _report_stats(self) -> None:
        """Log the combined download and skip count and any task failures."""
        log.info("Successfully downloaded/skipped %d dictionaries.", self._count)
        if self._exceptions:
            log.error("%d download tasks failed.", len(self._exceptions))

    def shutdown(self) -> None:
        """Wait for all tasks, close HTTP sessions, and log download counts.

        Repeated calls have no effect. Task failures remain available to
        raise_for_exceptions().
        """
        if self._shutdown:
            return
        self._shutdown = True
        # HTML tasks can still queue dictionary downloads while shutting down.
        self._html_executor.shutdown(wait=True)
        self._download_executor.shutdown(wait=True)
        for s in self._sessions:
            s.close()
        self._report_stats()

    def raise_for_exceptions(self) -> None:
        """Raise the task failures collected so far.

        This method does not wait for pending tasks or clear past failures.

        Raises:
            BaseExceptionGroup: If any tasks failed. The group is an
                ExceptionGroup if all failures are instances of Exception.
        """
        if self._exceptions:
            msg = "Download tasks failed"
            raise BaseExceptionGroup(msg, self._exceptions)

    def __enter__(self) -> Self:
        """Return this spider for use in the with block."""
        return self

    def __exit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        """Shut down the spider on leaving the with block.

        Args:
            typ: Exception type, if any.
            exc: Exception instance, if any.
            tb: Traceback, if any.

        Returns:
            False so exceptions from the with block propagate.
        """
        self.shutdown()
        return False
