#!/usr/bin/env bash
# Fetch the Termux `python` package and extract the headers + libpython needed
# to cross-compile the GLES module for Android.
#
# Usage: ci/fetch_termux_python.sh [dest]      (default: ci/termux-python)
# Env:   TERMUX_REPO  (default: https://packages.termux.dev/apt/termux-main)
#        PY_VERSION   (default: 3.14)
set -euo pipefail

dest="${1:-ci/termux-python}"
repo="${TERMUX_REPO:-https://packages.termux.dev/apt/termux-main}"
pyver="${PY_VERSION:-3.14}"

mkdir -p "$dest"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

index="$repo/dists/stable/main/binary-aarch64/Packages"
echo "index: $index"
if ! curl -fsSL "$index" -o "$work/Packages"; then
  echo "plain index missing, trying .gz"
  curl -fsSL "$index.gz" -o "$work/Packages.gz"
  gzip -dc "$work/Packages.gz" > "$work/Packages"
fi

# pick the newest `python` package (exact name, not python-static etc.)
python3 - "$work/Packages" "$work/url" <<'PY'
import re, sys, urllib.parse
text = open(sys.argv[1], errors="ignore").read()
best = None
for block in text.split("\n\n"):
    fields = dict(
        line.split(": ", 1) for line in block.splitlines() if ": " in line
    )
    if fields.get("Package") != "python":
        continue
    ver = fields.get("Version", "")
    key = tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.\-~]", ver))
    if best is None or key > best[0]:
        best = (key, ver, fields["Filename"])
if not best:
    sys.exit("python package not found in index")
_, ver, fn = best
print(f"python {ver}: {fn}", file=sys.stderr)
open(sys.argv[2], "w").write(fn)
PY

filename="$(cat "$work/url")"
url="$repo/$filename"
echo "download: $url"
curl -fsSL "$url" -o "$work/python.deb"

# dpkg-deb is present on Debian/Ubuntu runners; fall back to ar+tar elsewhere.
if command -v dpkg-deb >/dev/null 2>&1; then
  dpkg-deb -x "$work/python.deb" "$work/root"
else
  ( cd "$work" && ar x python.deb && tar -xf data.tar.xz -C "$work/root" )
fi

prefix="$work/root/data/data/com.termux/files/usr"
test -d "$prefix/include/python$pyver" || { echo "headers missing in deb"; exit 1; }

rm -rf "$dest/include" "$dest/lib"
mkdir -p "$dest/lib"
cp -a "$prefix/include" "$dest/include"
cp -a "$prefix/lib/libpython$pyver.so"* "$dest/lib/" 2>/dev/null || true

echo "ok: $dest"
ls -l "$dest/lib" | head -5
