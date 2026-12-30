#!/usr/bin/env bash
# Installs the two PDF table readers Larch uses when they are there, into Larch's data directory:
# Docling (MIT) in <data dir>/docling, with its layout and table models (about 670 MB), and the
# tiny models of Indra OCR (Apache 2.0, about 1 MB), the second reader that checks Docling's
# cells, in <data dir>/indra. Larch runs both offline, so this is the only step that downloads.
# With --potatr it also installs POTATR (Kensho, MIT, about 120 MB) into Docling's environment and
# <data dir>/potatr: the second reader in place of Indra when LARCH_PDF_POTATR=1 (a preview).
# Usage: scripts/install-table-readers.sh [--data-dir DIR] [--potatr]   (macOS and Linux)
set -euo pipefail
fail() { echo "install-table-readers: $1" >&2; exit 1; }
# The versions Larch's table scores were measured with (28 Dec 2026). Larch's cache of what each
# read is keyed by its version, so another one reads every PDF again.
docling=2.159.2
indra=1.3.1
onnxruntime=1.32.0
# Indra's tiny models, the Apache 2.0 ones: never its default models, whose license forbids use in
# a product that competes with their maker's.
indra_models=datalab-to/indra-tiny
indra_models_tag=v1
# POTATR's code (not on PyPI) and weights, by commit: measured 30 Dec 2026.
potatr_version=0.2.0
potatr_code=https://github.com/kensho-technologies/POTATR/archive/fdb8f57c5124ff27ad7c12bcb976b48a615f1131.tar.gz
potatr_models=kensho/POTATR-v1.1-Pub
potatr_models_rev=4f853618bb4393a191ac1cd45ae86e2774b37c3a
data=
potatr=
while [ $# -gt 0 ]; do
  case "$1" in
    --data-dir) [ $# -ge 2 ] || fail '--data-dir needs a folder'; data=$2; shift 2 ;;
    --potatr) potatr=1; shift ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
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
# add PYTHON PACKAGE...: PACKAGEs installed into PYTHON's environment.
add() {
  local python=$1; shift
  if command -v uv >/dev/null; then uv pip install --quiet --python "$python" "$@"
  else "$python" -m pip install --quiet "$@"; fi
}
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
venv "$data/docling" "docling==$docling"
"$data/docling/venv/bin/docling-tools" models download layout tableformer -o "$data/docling/models"
venv "$data/indra" "indra-ocr==$indra" "onnxruntime==$onnxruntime"
"$data/indra/venv/bin/python" -I -c 'import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' \
  "$indra_models" "$indra_models_tag" "$data/indra/models"
if [ -n "$potatr" ]; then
  # Into Docling's environment, which has the torch it runs on. A tarball, not git+: a Mac without
  # developer tools has no git, and the tarball no git history to take the version from.
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_POTATR=$potatr_version add "$data/docling/venv/bin/python" "potatr @ $potatr_code"
  mkdir -p "$data/potatr"
  cp "$(dirname "$0")/potatr-tables.py" "$data/potatr/"
  "$data/docling/venv/bin/python" -I -c 'import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' \
    "$potatr_models" "$potatr_models_rev" "$data/potatr/models"
  echo "POTATR is installed too: LARCH_PDF_POTATR=1 makes it the second reader."
fi
echo "Docling $docling and Indra $indra (tiny models) are installed in $data: Larch reads PDF tables with them from now on."
