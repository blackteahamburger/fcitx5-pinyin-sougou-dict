# fcitx5-pinyin-sougou-dict

Monthly [Sogou Cell Dictionary](https://pinyin.sogou.com/dict/) builds for Fcitx 5 and Rime.

Each build combines all input dictionaries, keeps the highest-weight entry for
each word and pronunciation, and sorts the entries by word. Different
pronunciations of the same word are preserved.

**THE UNLICENSE APPLIES TO THE CODE ONLY.** See [DISCLAIMER.md](DISCLAIMER.md)
for third-party dictionary rights, terms of use, and contact information.

## Installation

### Gentoo

Install [`app-dicts/fcitx-pinyin-sougou-dict`](https://github.com/gentoo-zh/overlay/tree/master/app-dicts/fcitx-pinyin-sougou-dict)
from [gentoo-zh](https://github.com/gentoo-zh/overlay).

### Prebuilt dictionaries

Download the file for your input method from the
[latest release](https://github.com/blackteahamburger/fcitx5-pinyin-sougou-dict/releases/latest)
and copy it to the corresponding directory. Create the directory if necessary.

| Input method | File | Directory |
| --- | --- | --- |
| Fcitx 5 Pinyin | `sougou.dict` | `~/.local/share/fcitx5/pinyin/dictionaries/` |
| Fcitx 5 Rime | `sougou.dict.yaml` | `~/.local/share/fcitx5/rime/` |
| IBus Rime | `sougou.dict.yaml` | `~/.config/ibus/rime/` |

## Build from source

Run the commands below from the repository root. Use a recent stable Rust
toolchain to install the [imewlconverter](https://github.com/studyzy/imewlconverter)
CLI with support for `--dedup=word-code` and `--sort`. CI tracks the same Git branch.

```sh
cargo install --git https://github.com/studyzy/imewlconverter.git \
  --branch master --locked --bin imewlconverter imewl-app
```

Place your own `.scel` files in `sougou_dict/<category>/`, one subdirectory
per category.

> [!WARNING]
> Automated downloads may be subject to restrictions under the
> [applicable terms of use](DISCLAIMER.md#rights-and-permissions).
> Review these terms and obtain any required permissions before
> using `download.py`.

Alternatively, to download dictionaries with Python 3.15 or later,
run the following commands.

```sh
python -m pip install -r requirements.txt
python download.py
```

Run `make clean` after changing the input files or updating the converter.
It removes generated files and keeps your `.scel` files.
If Linux reports `Argument list too long` for a large collection, run
`ulimit -S -s 32768` in the build shell before starting Make.

### Fcitx 5 Pinyin

The converter writes the Fcitx 5 binary dictionary directly.

```sh
make build_fcitx
sudo make install_fcitx
```

### Rime

```sh
make build_rime
sudo make install_rime
```

## License

The project code is released under [the Unlicense](LICENSE).
See [DISCLAIMER.md](DISCLAIMER.md) for the dictionary data.
