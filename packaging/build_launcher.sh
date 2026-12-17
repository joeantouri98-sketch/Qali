#!/usr/bin/env bash
# Build the Qali launcher for Windows, macOS and Linux (packaging/launcher), from any OS with Go 1.22+.
#
#   packaging/build_launcher.sh
#
# Writes dist/launcher/:
#   Qali.exe, Qali-arm64.exe          Windows x64 and Arm64
#   Qali.app, Qali-macOS.zip          macOS, one universal app (Apple Silicon and Intel), not signed
#   qali-linux-x86_64, qali-linux-aarch64
#
# The version comes from src/qali/_version.py: a launcher used outside a checkout installs that release
# (tag v<version>) from GitHub, so build it after bumping the version. The icons and the Windows file
# version come from Qali.png (needs Pillow: the project's Python has it).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
version="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$root/src/qali/_version.py")"
python="${PYTHON:-$root/.venv/bin/python}"
[ -x "$python" ] || python="$(command -v python3)"
out="$root/dist/launcher"
mkdir -p "$out"
cd "$root/packaging/launcher"
flags="-s -w -X main.version=$version"

"$python" make_icon_syso.py "$root/Qali.png" "$version"
GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -ldflags "$flags -H windowsgui" -o "$out/Qali.exe" .
GOOS=windows GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -ldflags "$flags -H windowsgui" -o "$out/Qali-arm64.exe" .
rm -f rsrc_windows_*.syso

tmp="$(mktemp -d)"
GOOS=darwin GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -ldflags "$flags" -o "$tmp/amd64" .
GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -ldflags "$flags" -o "$tmp/arm64" .
"$python" make_macos_app.py "$tmp/amd64" "$tmp/arm64" "$root/Qali.png" "$version" "$out"
rm -rf "$tmp"

GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -ldflags "$flags" -o "$out/qali-linux-x86_64" .
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -ldflags "$flags" -o "$out/qali-linux-aarch64" .
echo "built the Qali $version launchers in $out"
