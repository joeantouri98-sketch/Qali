"""Make Qali.app (and Qali-macOS.zip) from the launcher's macOS builds, on any OS.

    python packaging/launcher/make_macos_app.py <qali-darwin-amd64> <qali-darwin-arm64> <Qali.png> <version> <out dir>

Joins the two builds into one universal Mach-O (the job of Apple's lipo), writes the bundle
(Contents/MacOS/Qali, Contents/Info.plist, Contents/Resources/Qali.icns) and zips it with the
executable bit kept. Needs Pillow. The app is not signed: see README.md here.
"""

from __future__ import annotations

import plistlib
import shutil
import struct
import sys
import zipfile
from pathlib import Path

from PIL import Image

ALIGN = 14                                       # 2**14: the slice alignment lipo uses for arm64 and x86_64


def universal(slices: list[bytes]) -> bytes:
    """A fat Mach-O holding *slices* (64-bit Mach-O files)."""
    header = struct.pack(">II", 0xCAFEBABE, len(slices))
    offset = 1 << ALIGN
    table, body = b"", b""
    for data in slices:
        magic, cputype, cpusubtype = struct.unpack_from("<III", data)
        if magic != 0xFEEDFACF:
            raise SystemExit("not a 64-bit Mach-O file")
        table += struct.pack(">iiIII", cputype, cpusubtype & 0x00FFFFFF, offset, len(data), ALIGN)
        body += data
        pad = (-(offset + len(data))) % (1 << ALIGN)
        body += b"\0" * pad
        offset += len(data) + pad
    head = header + table
    return head + b"\0" * ((1 << ALIGN) - len(head)) + body


def icns(png: Path, target: Path) -> None:
    img = Image.open(png).convert("RGBA")
    side = max(img.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    square.resize((1024, 1024), Image.LANCZOS).save(target, format="ICNS")


def main() -> None:
    amd64, arm64, png, version, out = sys.argv[1:6]
    out_dir = Path(out)
    app = out_dir / "Qali.app"
    shutil.rmtree(app, ignore_errors=True)
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Resources").mkdir()
    exe = app / "Contents" / "MacOS" / "Qali"
    exe.write_bytes(universal([Path(amd64).read_bytes(), Path(arm64).read_bytes()]))
    exe.chmod(0o755)
    icns(Path(png), app / "Contents" / "Resources" / "Qali.icns")
    info = {
        "CFBundleName": "Qali", "CFBundleDisplayName": "Qali", "CFBundleIdentifier": "io.github.joeantouri98-sketch.qali",
        "CFBundleExecutable": "Qali", "CFBundleIconFile": "Qali.icns", "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version, "CFBundleVersion": version, "LSMinimumSystemVersion": "11.0",
        "NSHighResolutionCapable": True, "NSHumanReadableCopyright": "GPL-3.0-or-later, Youssef Antoury",
    }
    with open(app / "Contents" / "Info.plist", "wb") as fh:
        plistlib.dump(info, fh)
    archive = out_dir / "Qali-macOS.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in [app, *sorted(app.rglob("*"))]:
            arcname = path.relative_to(out_dir).as_posix()
            if path.is_dir():
                zi = zipfile.ZipInfo(arcname + "/")
                zi.external_attr = (0o40755 << 16) | 0x10
                zf.writestr(zi, b"")
            else:
                zi = zipfile.ZipInfo(arcname)
                zi.external_attr = ((0o100755 if path == exe else 0o100644) << 16)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, path.read_bytes())
    print(f"wrote {app} and {archive}")


if __name__ == "__main__":
    main()
