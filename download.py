#!/usr/bin/env python3
"""Download Sougou dictionaries from the command line."""

import argparse
import logging
from pathlib import Path

from sougou_dict_spider import SougouDictSpider


def main() -> None:
    """Download dictionaries and raise an exception group if any worker failed."""
    parser = argparse.ArgumentParser(
        description="A Sougou dictionary spider.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--directory",
        "-d",
        type=Path,
        help=(
            "The directory to save Sougou dictionaries.\n"
            f"Default: {SougouDictSpider.DEFAULT_SAVE_PATH}"
        ),
        metavar="DIR",
    )
    parser.add_argument(
        "--categories",
        "-c",
        nargs="+",
        help=(
            "List of category indices to be downloaded.\n"
            "Categories are not separated to their subcategories.\n"
            "Special category 0 is for dictionaries "
            "that do not belong to any categories.\n"
            "Download all categories (including 0) by default."
        ),
        metavar="CATEGORY",
    )
    parser.add_argument(
        "--exclude",
        "-e",
        nargs="+",
        help=(
            "List of dictionary indices to exclude downloading.\n"
            "Default (invalid dictionaries): "
            f"{', '.join(sorted(SougouDictSpider.DEFAULT_EXCLUDE_LIST))}"
        ),
        metavar="DICTIONARY",
    )
    parser.add_argument(
        "--concurrent-downloads",
        "-j",
        type=int,
        help=(
            "Set the number of parallel dictionary downloads.\n"
            f"Default: {SougouDictSpider.DEFAULT_CONCURRENT_DOWNLOADS}"
        ),
        metavar="N",
    )
    parser.add_argument(
        "--max-retries",
        "-m",
        type=int,
        help=(
            "Set the maximum number of retries.\n"
            f"Default: {SougouDictSpider.DEFAULT_MAX_RETRIES}"
        ),
        metavar="N",
    )
    parser.add_argument(
        "--timeout",
        "-t",
        nargs="+",
        type=float,
        help=(
            "Set connect and read timeouts in seconds.\n"
            "Use one value for both or two values in that order.\n"
            f"Default: {SougouDictSpider.DEFAULT_TIMEOUT[0]:g}s connect, "
            f"{SougouDictSpider.DEFAULT_TIMEOUT[1]:g}s read"
        ),
        metavar=("CONNECT", "READ"),
    )
    parser.add_argument(
        "--force",
        "-f",
        action=argparse.BooleanOptionalAction,
        default=SougouDictSpider.DEFAULT_FORCE,
        help=(
            "Force re-download of existing files.\n"
            f"Default: {SougouDictSpider.DEFAULT_FORCE}"
        ),
    )
    parser.add_argument(
        "--debug",
        "-D",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Output debug info.\nDefault: False",
    )
    parser.add_argument(
        "--error",
        "-E",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Output only error info.\nIgnored if --debug is specified.\nDefault: False"
        ),
    )
    args = parser.parse_args()
    if args.timeout is not None:
        if len(args.timeout) not in {1, 2}:
            parser.error("-t/--timeout expects one or two values")
        args.timeout = (
            args.timeout[0] if len(args.timeout) == 1 else tuple(args.timeout)
        )

    logging.basicConfig(
        format="%(levelname)s:%(message)s",
        level=logging.DEBUG
        if args.debug
        else logging.ERROR
        if args.error
        else logging.INFO,
    )
    with SougouDictSpider(
        args.categories,
        args.directory,
        args.exclude,
        args.concurrent_downloads,
        args.max_retries,
        args.timeout,
        force=args.force,
    ) as dict_spider:
        dict_spider.download_dicts()
    dict_spider.raise_for_exceptions()


if __name__ == "__main__":
    main()
