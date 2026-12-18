"""Low-level binary reader used by every other module."""
import struct


class ParseError(Exception):
    pass


class Reader:
    __slots__ = ("data", "pos", "names", "pkg")

    def __init__(self, data, pos=0, names=None, pkg=None):
        self.data = data
        self.pos = pos
        self.names = names
        self.pkg = pkg

    # ---- primitives -------------------------------------------------
    def _unpack(self, fmt, size):
        if self.pos + size > len(self.data):
            raise ParseError("read past end (pos=%d size=%d len=%d)" % (self.pos, size, len(self.data)))
        v = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return v

    def skip(self, n):
        if n < 0 or self.pos + n > len(self.data):
            raise ParseError("skip out of range (pos=%d n=%d len=%d)" % (self.pos, n, len(self.data)))
        self.pos += n

    def u8(self):
        return self._unpack("<B", 1)[0]

    def i8(self):
        return self._unpack("<b", 1)[0]

    def u16(self):
        return self._unpack("<H", 2)[0]

    def i16(self):
        return self._unpack("<h", 2)[0]

    def u32(self):
        return self._unpack("<I", 4)[0]

    def i32(self):
        return self._unpack("<i", 4)[0]

    def u64(self):
        return self._unpack("<Q", 8)[0]

    def i64(self):
        return self._unpack("<q", 8)[0]

    def f32(self):
        return self._unpack("<f", 4)[0]

    def f64(self):
        return self._unpack("<d", 8)[0]

    def bool32(self):
        v = self.u32()
        if v > 1:
            raise ParseError("bad bool32 %d at %d" % (v, self.pos - 4))
        return bool(v)

    def bytes(self, n):
        if n < 0 or self.pos + n > len(self.data):
            raise ParseError("bad byte count %d at %d" % (n, self.pos))
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return bytes(b)

    def guid(self):
        a, b, c, d = self._unpack("<IIII", 16)
        return "%08X%08X%08X%08X" % (a, b, c, d)

    def fstring(self):
        n = self.i32()
        if n == 0:
            return ""
        if n < 0:
            n = -n
            if n > 1 << 20:
                raise ParseError("bad fstring length %d" % -n)
            raw = self.bytes(n * 2)
            return raw.decode("utf-16-le", "replace").rstrip("\x00")
        if n > 1 << 22:
            raise ParseError("bad fstring length %d" % n)
        raw = self.bytes(n)
        return raw.decode("latin-1").rstrip("\x00")

    def fname(self):
        idx = self.i32()
        num = self.i32()
        if self.names is None or idx < 0 or idx >= len(self.names):
            raise ParseError("bad FName index %d at %d" % (idx, self.pos - 8))
        s = self.names[idx]
        if num:
            s = "%s_%d" % (s, num - 1)
        return s

    def array(self, fn, limit=1 << 24):
        n = self.i32()
        if n < 0 or n > limit:
            raise ParseError("bad array count %d at %d" % (n, self.pos - 4))
        return [fn() for _ in range(n)]

    def obj(self):
        """FPackageIndex -> readable path string."""
        idx = self.i32()
        if self.pkg is None:
            return idx
        return self.pkg.resolve(idx)

    def remaining(self):
        return len(self.data) - self.pos
