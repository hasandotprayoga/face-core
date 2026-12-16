"""Write a plain white 320x240 PNG (standard library only). Used by CI to exercise the examples
without any photo of a person: the expected result is NO_FACE.

    python3 scripts/blank_png.py out.png
"""
import struct
import sys
import zlib


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


w, h = 320, 240
raw = b"".join(b"\x00" + b"\xff" * (w * 3) for _ in range(h))
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
    + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
with open(sys.argv[1], "wb") as f:
    f.write(png)
