#!/usr/bin/env bash
# Installs the two PDF table readers Larch uses when they are there, into Larch's data directory:
# Docling (MIT) in <data dir>/docling, with its layout and table models (about 670 MB), and the
# tiny models of Indra OCR (Apache 2.0, about 1 MB), a second table reader, in <data dir>/indra.
# Larch runs both offline, so this is the only step that downloads.
# Usage: scripts/install-table-readers.sh [--data-dir DIR]   (macOS and Linux)
set -euo pipefail
fail() { echo "install-table-readers: $1" >&2; exit 1; }
# The versions Larch's table scores were measured with (28 Dec 2026). Larch's cache of what each
# read is keyed by its version, so another one reads every PDF again. Only these three packages
# are pinned: what they depend on is whatever version their own ranges allow on the day, with no
# hashes, so two installs can differ (the release's Mac package pins all of it by hash). On Linux,
# PyPI's PyTorch brings NVIDIA's CUDA libraries, about 4 GB that Docling does not use on a CPU.
docling=2.159.2
indra=1.3.1
onnxruntime=1.32.0
# Each model repository at the commit the scores were measured with, as Docling's own
# `docling-tools models download layout tableformer` lays them out (it takes "main" and a tag,
# which can move). Indra's are its tiny models, the Apache 2.0 ones (tag v1): never its default
# models, whose license forbids use in a product that competes with their maker's.
docling_models=(
  docling-project/docling-layout-heron 8f39ad3c0b4c58e9c2d2c84a38465abf757272d8
  docling-project/docling-layout-heron-onnx 40bde044036bb181c130ddf6c51792187268748f
  docling-project/docling-models fc0f2d45e2218ea24bce5045f58a389aed16dc23
)
indra_models=(datalab-to/indra-tiny 3ad0f39b22b21028792139f257a80986b51ea51b)
data=
while [ $# -gt 0 ]; do
  case "$1" in
    --data-dir) [ $# -ge 2 ] || fail '--data-dir needs a folder'; data=$2; shift 2 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) fail "unknown option: $1" ;;
  esac
done
if [ -z "$data" ]; then
  # Larch's own rule: ~/Library/Application Support on macOS, else $XDG_DATA_HOME when it is
  # absolute, else ~/.local/share.
  case "$(uname -s)" in
    Darwin) data="$HOME/Library/Application Support/larch" ;;
    Linux)
      base=${XDG_DATA_HOME:-}
      case "$base" in /*) ;; *) base="$HOME/.local/share" ;; esac
      data="$base/larch" ;;
    *) fail 'unsupported OS: use --data-dir, or set LARCH_DOCLING and LARCH_INDRA to the programs' ;;
  esac
fi
# venv DIR PACKAGE...: a Python environment in DIR/venv with PACKAGEs installed.
venv() {
  local dir=$1; shift
  mkdir -p "$dir"
  if command -v uv >/dev/null; then
    # uv brings a Python of its own when this machine has none new enough.
    uv venv --quiet --allow-existing --python 3.12 "$dir/venv"
    uv pip install --quiet --python "$dir/venv/bin/python" "$@"
  else
    local py
    py=$(command -v python3 || true)
    [ -n "$py" ] || fail 'needs uv (https://docs.astral.sh/uv/) or Python 3.11 or later'
    # On a Mac without developer tools /usr/bin/python3 is a stub that stops to install them.
    if [ "$(uname -s)" = Darwin ] && [ "$py" = /usr/bin/python3 ] && ! xcode-select -p >/dev/null 2>&1; then
      fail 'needs uv (https://docs.astral.sh/uv/) or a Python 3.11 or later, such as Homebrew'"'"'s'
    fi
    # onnxruntime, which Indra runs on, has wheels for Python 3.11 and later only.
    "$py" -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
      || fail "needs Python 3.11 or later, and $py is older: install uv, or a newer Python"
    "$py" -m venv "$dir/venv"
    "$dir/venv/bin/python" -m pip install --quiet "$@"
  fi
}
# Hugging Face's Xet transfer is refused on some networks; plain HTTPS works everywhere.
export HF_HUB_DISABLE_XET=1
# models PYTHON DIR FLAT REPO REVISION...: each REPO's files at REVISION, in DIR/<owner>--<name>,
# or in DIR itself when FLAT is 1 (one repository).
models() {
  "$1" -I -c 'import sys
from huggingface_hub import snapshot_download
folder, flat, pins = sys.argv[1], sys.argv[2] == "1", sys.argv[3:]
for repo, revision in zip(pins[::2], pins[1::2]):
    snapshot_download(repo, revision=revision,
                      local_dir=folder if flat else folder + "/" + repo.replace("/", "--"))' "${@:2}"
}
venv "$data/docling" "docling==$docling"
models "$data/docling/venv/bin/python" "$data/docling/models" 0 "${docling_models[@]}"
venv "$data/indra" "indra-ocr==$indra" "onnxruntime==$onnxruntime"
models "$data/indra/venv/bin/python" "$data/indra/models" 1 "${indra_models[@]}"
echo "Docling $docling and Indra $indra (tiny models) are installed in $data: Larch reads PDF tables with them from now on."
