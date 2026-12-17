"""Write rsrc_windows_<arch>.syso: the Qali icon (and version information) as a Windows resource for Qali.exe.

    python packaging/launcher/make_icon_syso.py [Qali.png] [version]

Go links any .syso file in the package folder into the exe, so `go build` then gives Qali.exe its icon.
The object is a COFF file with one .rsrc section: RT_ICON images (PNG-compressed, 16 to 256 px),
an RT_GROUP_ICON directory and an RT_VERSION block. Needs Pillow.
"""

from __future__ import annotations

import io
import struct
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SIZES = (16, 24, 32, 48, 64, 128, 256)
RT_ICON, RT_GROUP_ICON, RT_VERSION = 3, 14, 16
LANG = 0x0409                       # English (United States)
MACHINES = {"amd64": 0x8664, "arm64": 0xAA64}
RELOC_ADDR32NB = {"amd64": 3, "arm64": 2}   # IMAGE_REL_AMD64_ADDR32NB, IMAGE_REL_ARM64_ADDR32NB


def icon_images(png: Path) -> list[tuple[int, bytes]]:
    img = Image.open(png).convert("RGBA")
    side = max(img.size)                          # pad to a square, centred
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    out = []
    for s in SIZES:
        buf = io.BytesIO()
        square.resize((s, s), Image.LANCZOS).save(buf, "PNG")
        out.append((s, buf.getvalue()))
    return out


def group_icon(images: list[tuple[int, bytes]]) -> bytes:
    data = struct.pack("<HHH", 0, 1, len(images))
    for i, (s, blob) in enumerate(images, start=1):
        wh = 0 if s >= 256 else s
        data += struct.pack("<BBBBHHIH", wh, wh, 0, 0, 1, 32, len(blob), i)
    return data


def _vs_block(key: str, value: bytes, typ: int, children: bytes = b"", value_len: int | None = None) -> bytes:
    """One VS_VERSIONINFO-style block: wLength, wValueLength, wType, key (UTF-16, NUL), padding, value, children."""
    k = (key + "\0").encode("utf-16-le")
    head_len = 6 + len(k)
    pad1 = b"\0" * ((4 - head_len % 4) % 4)
    body = value + b"\0" * ((4 - len(value) % 4) % 4)
    total = head_len + len(pad1) + len(body) + len(children)
    vlen = value_len if value_len is not None else len(value)
    return struct.pack("<HHH", total, vlen, typ) + k + pad1 + body + children


def version_info(version: str) -> bytes:
    parts = [int(x) for x in (version.split(".") + ["0", "0", "0"])[:4]]
    ms, ls = (parts[0] << 16) | parts[1], (parts[2] << 16) | parts[3]
    fixed = struct.pack("<13I", 0xFEEF04BD, 0x00010000, ms, ls, ms, ls, 0x3F, 0, 0x4, 0x1, 0, 0, 0)
    strings = b""
    for key, val in (("CompanyName", "Youssef Antoury"), ("FileDescription", "Qali Control Panel launcher"),
                     ("FileVersion", version), ("InternalName", "Qali"), ("LegalCopyright", "GPL-3.0-or-later"),
                     ("OriginalFilename", "Qali.exe"), ("ProductName", "Qali"), ("ProductVersion", version)):
        v = (val + "\0").encode("utf-16-le")
        strings += _vs_block(key, v, 1, value_len=len(val) + 1)
    table = _vs_block("040904B0", b"", 1, strings)
    sfi = _vs_block("StringFileInfo", b"", 1, table)
    var = _vs_block("Translation", struct.pack("<HH", LANG, 1200), 0)
    vfi = _vs_block("VarFileInfo", b"", 1, var)
    return _vs_block("VS_VERSION_INFO", fixed, 0, sfi + vfi)


def rsrc_section(entries: dict[int, list[tuple[int, bytes]]]) -> tuple[bytes, list[int]]:
    """The .rsrc section for {type: [(id, data)]} (one language each), and the offsets of its data RVAs."""
    types = sorted(entries)
    n_leaves = sum(len(v) for v in entries.values())
    dir_size = lambda n: 16 + 8 * n                     # noqa: E731
    root = dir_size(len(types))
    names = sum(dir_size(len(entries[t])) for t in types)
    langs = n_leaves * dir_size(1)
    data_entries_at = root + names + langs
    data_at = data_entries_at + 16 * n_leaves

    out = bytearray(data_at)
    relocs = []

    def put_dir(off, items):            # items: [(id, offset, is_subdir)]
        struct.pack_into("<IIHHHH", out, off, 0, 0, 0, 0, 0, len(items))
        for i, (ident, target, sub) in enumerate(items):
            struct.pack_into("<II", out, off + 16 + 8 * i, ident, target | (0x80000000 if sub else 0))

    name_off = root
    lang_off = root + names
    entry_off = data_entries_at
    blobs = bytearray()
    root_items = []
    for t in types:
        root_items.append((t, name_off, True))
        name_items = []
        name_dir = name_off
        name_off += dir_size(len(entries[t]))
        for ident, blob in entries[t]:
            name_items.append((ident, lang_off, True))
            put_dir(lang_off, [(LANG, entry_off, False)])
            lang_off += dir_size(1)
            rva = data_at + len(blobs)
            struct.pack_into("<IIII", out, entry_off, rva, len(blob), 0, 0)
            relocs.append(entry_off)
            entry_off += 16
            blobs += blob + b"\0" * ((8 - len(blob) % 8) % 8)
        put_dir(name_dir, name_items)
    put_dir(0, root_items)
    return bytes(out + blobs), relocs


def coff(section: bytes, relocs: list[int], arch: str) -> bytes:
    header_size, shdr_size = 20, 40
    raw_at = header_size + shdr_size
    reloc_at = raw_at + len(section)
    sym_at = reloc_at + 10 * len(relocs)
    obj = struct.pack("<HHIIIHH", MACHINES[arch], 1, 0, sym_at, 1, 0, 0)
    characteristics = 0x40000040                     # initialised data, readable
    obj += struct.pack("<8sIIIIIIHHI", b".rsrc", 0, 0, len(section), raw_at, reloc_at, 0, len(relocs), 0,
                       characteristics)
    obj += section
    for r in relocs:
        obj += struct.pack("<IIH", r, 0, RELOC_ADDR32NB[arch])
    obj += struct.pack("<8sIhHBB", b".rsrc", 0, 1, 0, 3, 0)    # the section's symbol
    obj += struct.pack("<I", 4)                                   # empty string table
    return obj


def main() -> None:
    png = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "Qali.png"
    version = sys.argv[2] if len(sys.argv) > 2 else "3.4.0"
    images = icon_images(png)
    entries = {RT_ICON: [(i, blob) for i, (_s, blob) in enumerate(images, start=1)],
               RT_GROUP_ICON: [(1, group_icon(images))],
               RT_VERSION: [(1, version_info(version))]}
    section, relocs = rsrc_section(entries)
    for arch in MACHINES:
        target = HERE / f"rsrc_windows_{arch}.syso"
        target.write_bytes(coff(section, relocs, arch))
        print(f"wrote {target.name} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
