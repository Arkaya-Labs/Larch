#!/usr/bin/env bash
# Installs docling.rs (MIT, https://github.com/docling-project/docling.rs), the Rust port of Docling,
# with its layout and accurate TableFormer models (Apache 2.0 / CDLA-Permissive-2.0, about 514 MB),
# into <data dir>/docling-rs. Larch prefers it to the Python Docling of install-table-readers.sh and
# runs it offline, so this is the only step that downloads. No Python is needed.
# Usage: scripts/install-docling-rs.sh [--data-dir DIR]   (macOS arm64; Linux builds from source)
set -euo pipefail
fail() { echo "install-docling-rs: $1" >&2; exit 1; }
# The version Larch's page-text scores were measured with (1 Jan 2027). Larch's cache of what it
# read is keyed by this version, so another one reads every PDF again.
version=2.132.1
mac_sha=e69706ae6d2430be66655a52933765fc742de1720b2bf6674124373eeaae8844
# The fp32 models those scores used. docling.rs's models-v1 release is rolling, so each file is
# checked: a changed model is an error here, not a silent change in what Larch reads.
models_sums='4f6125ab049d2844c85f13f3d9db527c6aeee88e5da2cf15e08379d456ad55d2  layout_heron.onnx
a3cd88ae198bd8ae3338fbb89cf2f054474c964ae5001611727db7240eaf1125  tableformer/bbox.onnx
e936773730de30a2d10528f69e064fd9fd222259aa65078c421f3186b5b7e36a  tableformer/bbox.onnx.data
6d375047368e0374dff7cb60bfda4df2cc459f05ec091b6223ec082b8155fd53  tableformer/decoder.onnx
e72d3dff7a2cf4b6f490facb8518dc134ab715e483e8cdbd7e914fd5f19c20bd  tableformer/decoder.onnx.data
c87f0ff1c314179921c0332bbee6bb1207535643a132a4a9dc4905d3a3f573a5  tableformer/decoder_kv.onnx
e71523a8b7603f983088b04c9d5cb4203be117e4a0e5950028ae46a9e98103eb  tableformer/decoder_kv.onnx.data
59846d2639dff5d18c2d356c77f629465d9dde8c63ab48d39a92d32609e94a99  tableformer/decoder_kv_layers.onnx
6042884931d4a5b0c651676e53d7b40d6658fbc3d0c197ed5bf37386ff8aa96b  tableformer/encoder.onnx'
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
    *) fail 'unsupported OS: use --data-dir, or set LARCH_DOCLING to the program' ;;
  esac
fi
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
dest="$data/docling-rs"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$dest"
repo=https://github.com/docling-project/docling.rs
if [ "$(uname -s)/$(uname -m)" = Darwin/arm64 ]; then
  curl -fsSL -o "$tmp/drs.tgz" "$repo/releases/download/v$version/docling-rs-v$version-aarch64-apple-darwin.tar.gz"
  [ "$(sha256 "$tmp/drs.tgz" | cut -d' ' -f1)" = "$mac_sha" ] || fail 'the docling-rs download has the wrong SHA-256'
  tar xzf "$tmp/drs.tgz" -C "$dest"
else
  command -v cargo >/dev/null || fail 'no prebuilt docling-rs for this system and no cargo to build it'
  cargo install --locked --root "$tmp/root" docling-cli --version "=$version"
  cp "$tmp/root/bin/docling-rs" "$dest/"
fi
# Each model straight from the release (its own download script stopped on macOS at an empty
# optional asset, 1 Jan 2027), then checked against the sums above.
rm -rf "$dest/models.new" && mkdir -p "$dest/models.new/tableformer"
printf '%s\n' "$models_sums" | while read -r _ file; do
  curl -fsSL -o "$dest/models.new/$file" "$repo/releases/download/models-v1/${file#tableformer/}" \
    || fail "could not download the model $file"
  [ -s "$dest/models.new/$file" ] || fail "the model $file came down empty; not installed"
done
# Their license notices, which ship with them.
for f in MODELS_NOTICE.md LICENSE-Apache-2.0.txt LICENSE-CDLA-Permissive-2.0.txt; do
  curl -fsSL -o "$dest/models.new/$f" "$repo/releases/download/models-v1/$f"
done
printf '%s\n' "$models_sums" > "$dest/models.new/SHA256SUMS"
(cd "$dest/models.new" && sha256 -c SHA256SUMS >/dev/null) \
  || fail 'a docling.rs model has changed since Larch measured it; not installed'
rm -rf "$dest/models" && mv "$dest/models.new" "$dest/models"
"$dest/docling-rs" --version
echo "install-docling-rs: installed in $dest"
