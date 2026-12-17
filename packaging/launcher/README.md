# Qali launcher

One small program per OS that starts the Qali Control Panel and, on the first run, sets it up with
[uv](https://docs.astral.sh/uv/): uv itself if it is not on PATH, a Python 3.13 if none fits, and Qali's
packages. Build all of them with `packaging/build_launcher.sh` (Go 1.22+, any OS); they go to `dist/launcher`.

| OS | File | Install |
|----|------|---------|
| Windows | `Qali.exe` (x64), `Qali-arm64.exe` | Put it anywhere (or in a Qali checkout) and double-click. Pin it to Start if you like. |
| macOS | `Qali-macOS.zip` → `Qali.app` (Apple Silicon and Intel) | Unzip and drag `Qali.app` into Applications. |
| Linux | `qali-linux-x86_64`, `qali-linux-aarch64` | `chmod +x`, run it once from a terminal, and `--install` to add Qali to the applications menu. |

**Where Qali comes from.** In a checkout (the launcher in the folder of `pyproject.toml` or below it; on
macOS, `Qali.app` inside it) the launcher runs `uv sync --inexact` there and starts the checkout's Qali.
Anywhere else it installs the release of its own version (tag `v<version>`) from GitHub into its folder.

**Options.** `--update` installs or syncs again, `--repair` removes Qali's environment and sets it up again,
`--console` shows Qali's output, `--version`; Linux `--install`. The log is `launcher.log` in the
launcher's folder (Windows `%LOCALAPPDATA%\Qali\launcher`, macOS `~/Library/Application Support/Qali/launcher`,
Linux `~/.local/share/Qali/launcher`).

**Not signed.** Windows SmartScreen asks once ("More info" → "Run anyway"). On macOS, the first time,
right-click `Qali.app` → Open (or run `xattr -dr com.apple.quarantine /Applications/Qali.app`). Signing
needs a Windows code-signing certificate and an Apple Developer ID; the macOS app can then be signed and
notarized from any OS with `rcodesign`.

**Linux.** Qt needs the system library `libxcb-cursor` (`sudo apt install libxcb-cursor0`; Fedora
`xcb-util-cursor`); the launcher says so if it is missing.
