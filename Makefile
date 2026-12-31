.DELETE_ON_ERROR:

CONVERT = imewlconverter -i scel --dedup=word-code --sort word:asc

.PHONY: all
all: build

.PHONY: build
build: build_fcitx

.PHONY: build_fcitx
build_fcitx: sougou.dict

.PHONY: build_rime
build_rime: sougou.dict.yaml

# The shell expands the .scel glob, so Make cannot track individual input files.
# Run make clean after changing the dictionaries or updating the converter.
sougou.dict: Makefile
	test -d sougou_dict || { echo The sougou_dict folder does not exist!; exit 1; }
	$(CONVERT) -o libimebin -O "$@" sougou_dict/*/*.scel
	test -s "$@"

sougou.source.rime: Makefile
	test -d sougou_dict || { echo The sougou_dict folder does not exist!; exit 1; }
	$(CONVERT) -o rime -O "$@" sougou_dict/*/*.scel
	test -s "$@"

sougou.dict.yaml: sougou.source.rime
	printf -- '---\nname: sougou\nversion: "0.1"\nsort: by_weight\n...\n' > sougou.dict.yaml
	cat sougou.source.rime >> sougou.dict.yaml

.PHONY: install
install: install_fcitx

.PHONY: install_fcitx
install_fcitx: install_sougou_dict

.PHONY: install_rime
install_rime: install_sougou_dict_yaml

.PHONY: install_sougou_dict
install_sougou_dict: sougou.dict
	install -Dm644 sougou.dict -t $(DESTDIR)/usr/share/fcitx5/pinyin/dictionaries/

.PHONY: install_sougou_dict_yaml
install_sougou_dict_yaml: sougou.dict.yaml
	install -Dm644 sougou.dict.yaml -t $(DESTDIR)/usr/share/rime-data/

.PHONY: clean
clean:
	rm -f sougou.source.fcitx sougou.source.rime sougou.dict sougou.dict.yaml
