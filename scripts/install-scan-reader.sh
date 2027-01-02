#!/bin/sh
# Installs PaddleOCR-VL, the reader /meta-analysis uses for scanned pages and tables kept as
# pictures when it is there, into <data dir>/paddleocr, for Apple silicon Macs: a Python of its
# own (python-build-standalone) with the packages of the lock file pinned by hash, PaddlePaddle's
# layout model PP-DocLayoutV4, the official PaddleOCR-VL-1.8 GGUF and llama.cpp's llama-server,
# which runs that GGUF on Metal in about 3.7 GB. Every download is checked against its SHA-256
# and size below before it is used. Larch runs the reader offline, so this is the only step that
# downloads; setup runs it (larch-setup scans get), and so can a person.
# Usage: install-scan-reader.sh --data-dir DIR --lock FILE --script FILE
#   FILE for --lock: crates/larch-setup/release/scans/paddleocr-aarch64-apple-darwin.txt
#   FILE for --script: scripts/paddle-pages.py
# Licenses: PaddlePaddle, PaddleOCR, PaddleX and both models Apache-2.0, llama.cpp MIT; the
# packages' own licenses are in their dist-info folders. opencv-contrib-python's wheel bundles
# FFmpeg and codecs under the LGPL and the GPL (x264, x265): this script downloads that wheel from
# PyPI as pip would, and Larch does not redistribute it.
set -eu
fail() { echo "install-scan-reader: $1" >&2; exit 1; }

# python-build-standalone CPython 3.12.13, the build the table readers use (tables/readers.toml).
python_url=https://github.com/astral-sh/python-build-standalone/releases/download/20260718/cpython-3.12.13%2B20260718-aarch64-apple-darwin-install_only_stripped.tar.gz
python_sha=9a1e9e06175c10efd8378b904b07fa21bd791ab3345d7cdffeb4a76c9ff55903
# llama.cpp's own macOS arm64 build at tag b13898 (MIT). Its SHA-256 is pinned from a Mac download; until then
# LARCH_SCANS_LLAMA_SHA256 gives it, and without either the script refuses.
llama_tag=b13898
llama_url=https://github.com/ggml-org/llama.cpp/releases/download/$llama_tag/llama-$llama_tag-bin-macos-arm64.tar.gz
llama_sha=${LARCH_SCANS_LLAMA_SHA256:-}
# Model files: repo revision file size sha256 destination (under <data dir>/paddleocr).
models='
PaddlePaddle/PP-DocLayoutV4 d77d29861881a39d6ca2585a586c34d8e0caffb1 inference.json 1277796 9c4cdcecfee996d8c3f209b896ed10171e5e82821e8de5fdeecdef8769a3793b paddlex/official_models/PP-DocLayoutV4
PaddlePaddle/PP-DocLayoutV4 d77d29861881a39d6ca2585a586c34d8e0caffb1 inference.pdiparams 135557882 7d05848c1c8639b11c550b3579c46050079489d1dceb236e84c373ba29cbcc8b paddlex/official_models/PP-DocLayoutV4
PaddlePaddle/PP-DocLayoutV4 d77d29861881a39d6ca2585a586c34d8e0caffb1 inference.yml 1482 12073ce49d0f7c96fc5ad5ebda2098267913b6b4a21fe453a9085765034ee408 paddlex/official_models/PP-DocLayoutV4
PaddlePaddle/PP-DocLayoutV4 d77d29861881a39d6ca2585a586c34d8e0caffb1 README.md 19755 5048a35068574085a5f593d2062713955cee3493862dfbd5678a9b7af8ee4b8c paddlex/official_models/PP-DocLayoutV4
PaddlePaddle/PaddleOCR-VL-1.8-GGUF 160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2 PaddleOCR-VL-1.8-GGUF.gguf 935768736 01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac gguf
PaddlePaddle/PaddleOCR-VL-1.8-GGUF 160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2 PaddleOCR-VL-1.8-GGUF-mmproj.gguf 881770560 7562bdda11508e21e988791409a01b2e65a7e7dd97d8ecd5baec475ec76ab567 gguf
'

data= lock= script=
while [ $# -gt 0 ]; do
  case "$1" in
    --data-dir) [ $# -ge 2 ] || fail '--data-dir needs a folder'; data=$2; shift 2 ;;
    --lock) [ $# -ge 2 ] || fail '--lock needs a file'; lock=$2; shift 2 ;;
    --script) [ $# -ge 2 ] || fail '--script needs a file'; script=$2; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) fail "unknown option: $1" ;;
  esac
done
[ -n "$data" ] && [ -f "$lock" ] && [ -f "$script" ] || fail 'needs --data-dir, --lock and --script (see --help)'
[ "$(uname -s)-$(uname -m)" = Darwin-arm64 ] || fail 'PaddleOCR-VL is installed on Apple silicon Macs only'
[ -n "$llama_sha" ] || fail "no SHA-256 pinned for llama.cpp $llama_tag"

# get URL FILE SIZE SHA256: URL downloaded to FILE, refused unless its size and SHA-256 match (a
# size or hash of - is not checked: the model cards, which nothing reads).
get() {
  curl --fail --location --silent --show-error --retry 4 --output "$2" "$1" || fail "downloading $1"
  if [ "$3" != - ]; then
    [ "$(wc -c < "$2" | tr -d ' ')" = "$3" ] || fail "$1 is not $3 bytes"
  fi
  if [ "$4" != - ]; then
    [ "$(shasum -a 256 "$2" | cut -d' ' -f1)" = "$4" ] || fail "$1 does not have the SHA-256 it is pinned to"
  fi
}

# Everything is put together in a folder beside the reader's, which takes its place only when
# the whole install worked: a failure leaves the reader that was there.
mkdir -p "$data"
stage="$data/.paddleocr-staging"
rm -rf "$stage"
mkdir -p "$stage/paddleocr"
trap 'rm -rf "$stage"' EXIT
home="$stage/paddleocr"

echo 'Python'
get "$python_url" "$stage/python.tar.gz" - "$python_sha"
tar -xzf "$stage/python.tar.gz" -C "$stage"
mv "$stage/python" "$home/venv"
[ -e "$home/venv/bin/python" ] || ln -s python3.12 "$home/venv/bin/python"

echo 'Packages'
"$home/venv/bin/python3.12" -I -m pip install --no-deps --require-hashes --only-binary=:all: --no-compile \
  --disable-pip-version-check --no-warn-script-location --quiet -r "$lock" || fail 'installing the packages'
# Compiled once here, so no run writes into the folder (Larch runs the reader with -B).
"$home/venv/bin/python3.12" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash "$home/venv/lib/python3.12" >/dev/null \
  || fail 'compiling the packages'

echo 'Models'
echo "$models" | while read -r repo revision file size sha dest; do
  [ -n "$repo" ] || continue
  mkdir -p "$home/$dest"
  get "https://huggingface.co/$repo/resolve/$revision/$file" "$home/$dest/$file" "$size" "$sha"
done

echo 'llama-server'
get "$llama_url" "$stage/llama.tar.gz" - "$llama_sha"
mkdir -p "$home/llama"
tar -xzf "$stage/llama.tar.gz" -C "$home/llama" --strip-components 1
[ -x "$home/llama/llama-server" ] || fail "llama.cpp $llama_tag has no llama-server"

cp "$script" "$home/paddle-pages.py"
cp "$lock" "$home/packages.txt"
printf '%s\n' "$llama_tag" > "$home/llama/TAG"

# A reader this script did not install stays, under another name.
if [ -e "$data/paddleocr" ] && [ ! -e "$data/paddleocr/packages.txt" ]; then
  rm -rf "$data/paddleocr.before-setup"
  mv "$data/paddleocr" "$data/paddleocr.before-setup"
fi
rm -rf "$data/paddleocr"
mv "$home" "$data/paddleocr"
echo "PaddleOCR-VL is installed in $data/paddleocr"
