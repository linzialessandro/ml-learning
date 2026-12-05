"""Read members of a remote ZIP over HTTP range requests, without downloading it.

Used for the 1.8 GB CROHME 2023 archive on Zenodo: a few hundred test images
cost a few MB instead of the whole file.
"""
import io
import urllib.request
import zipfile


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos = url, block, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])
        self._cache = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _fetch(self, i):
        if i not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            lo = i * self.block
            hi = min(self.size, lo + self.block) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
            with urllib.request.urlopen(req) as r:
                self._cache[i] = r.read()
        return self._cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            i, off = divmod(self.pos, self.block)
            chunk = self._fetch(i)[off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_remote_zip(url):
    return zipfile.ZipFile(HttpRangeFile(url))


def read_member(raw, info):
    """Read one member given its ZipInfo, without the central directory.

    Lets a cached ``infolist()`` (pickled once) skip the slow listing of a
    363k-member archive on every run.
    """
    import struct
    import zlib

    raw.seek(info.header_offset)
    hdr = raw.read(30)
    if hdr[:4] != b"PK\x03\x04":
        raise ValueError("bad local header")
    name_len, extra_len = struct.unpack("<HH", hdr[26:30])
    raw.seek(info.header_offset + 30 + name_len + extra_len)
    data = raw.read(info.compress_size)
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    raise ValueError(f"unsupported compression {info.compress_type}")
