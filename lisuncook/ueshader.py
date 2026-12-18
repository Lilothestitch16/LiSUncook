"""Unreal Engine 4.2x D3D11 shader code containers.

Each cooked shader is stored as   [uint32 UncompressedSize][uint32 0][TArray<uint8> zlib code]
and the decompressed code is      [FD3D11ShaderResourceTable][DXBC][optional data][uint32 size]
"""
import re
import struct
import zlib

from . import dxbc as dx

ZLIB_HEADERS = (b"\x78\x9c", b"\x78\x01", b"\x78\xda", b"\x78\x5e")


class UEShader:
    def __init__(self, offset, code):
        self.offset = offset
        self.code = code
        self.srt = None
        self.ub_names = []
        self.optional = {}
        self.dxbc_bytes = None
        self.dxbc = None
        self.type_name = None
        self.vertex_factory = None
        self.permutation = None
        self.error = None
        self._parse()

    def _parse(self):
        c = self.code
        p = c.find(b"DXBC")
        if p < 0:
            self.error = "no DXBC in shader code"
            return
        size = struct.unpack_from("<I", c, p + 24)[0]
        self.dxbc_bytes = c[p:p + size]
        self._parse_optional(c[p + size:])
        self._parse_srt(c[:p])
        try:
            self.dxbc = dx.DXBC(self.dxbc_bytes)
        except Exception as e:  # DXIL containers, corrupt data
            self.error = str(e)

    def _parse_optional(self, tail):
        if len(tail) < 4:
            return
        total = struct.unpack_from("<I", tail, len(tail) - 4)[0]
        start = len(tail) - total if 4 <= total <= len(tail) else 0
        p = start
        end = len(tail) - 4
        while p + 5 <= end:
            key = chr(tail[p])
            ln = struct.unpack_from("<I", tail, p + 1)[0]
            data = tail[p + 5:p + 5 + ln]
            self.optional[key] = data
            p += 5 + ln
        u = self.optional.get("u")
        if u:
            try:
                n = struct.unpack_from("<i", u, 0)[0]
                q = 4
                names = []
                for _ in range(n):
                    ln = struct.unpack_from("<i", u, q)[0]
                    q += 4
                    if ln < 0:
                        s = u[q:q - 2 * ln].decode("utf-16-le").rstrip("\0")
                        q += -2 * ln
                    else:
                        s = u[q:q + ln].decode("latin-1").rstrip("\0")
                        q += ln
                    names.append(s)
                self.ub_names = names
            except Exception:
                pass
        n = self.optional.get("n")
        if n:
            self.debug_name = n.decode("latin-1", "replace").rstrip("\0")

    def _parse_srt(self, prefix):
        if len(prefix) < 4 or len(prefix) % 4:
            return
        words = struct.unpack("<%dI" % (len(prefix) // 4), prefix)
        try:
            p = 0
            bits = words[p]
            p += 1
            arrays = []
            while p < len(words):
                n = words[p]
                p += 1
                if n > 4096 or p + n > len(words):
                    raise ValueError
                arrays.append(words[p:p + n])
                p += n
            if len(arrays) < 4:
                return
            srt = {"bits": bits, "srv": arrays[0], "sampler": arrays[1], "uav": arrays[2],
                   "hashes": arrays[3] if len(arrays) > 3 else (),
                   "texture": arrays[4] if len(arrays) > 4 else ()}
            self.srt = srt
        except Exception:
            self.srt = None

    def bindings(self, kind):
        """Return {bind_slot: (ub_index, resource_index)} for 'srv','sampler','uav','texture'."""
        if not self.srt:
            return {}
        arr = self.srt.get(kind) or ()
        h = max(len(self.ub_names), (self.srt["bits"].bit_length()))
        out = {}
        for v in arr[h:]:
            if v == 0xFFFFFFFF:
                continue
            ub = v >> 24
            res = (v >> 8) & 0xFFFF
            bind = v & 0xFF
            out[bind] = (ub, res)
        return out

    @property
    def frequency(self):
        if self.dxbc:
            return dx.PROGRAM_NAME.get(self.dxbc.program.type, "Unknown")
        if self.dxbc_bytes and b"DXIL" in self.dxbc_bytes:
            return "DXIL"
        return "Unknown"

    @property
    def profile(self):
        return self.dxbc.program.profile if self.dxbc else "?"


def iter_shader_blobs(data, start=0, end=None):
    """Yield (offset_of_array, code_bytes) for every compressed UE shader in data."""
    if end is None:
        end = len(data)
    mv = data
    i = start + 12
    while i < end:
        j = -1
        for hdr in ZLIB_HEADERS:
            k = mv.find(hdr, i, end)
            if k >= 0 and (j < 0 or k < j):
                j = k
        if j < 0:
            return
        i = j
        if j >= start + 12:
            un, zero, cs = struct.unpack_from("<III", mv, j - 12)
            if 0 < cs <= end - j and 16 < un < 64 * 1024 * 1024:
                try:
                    code = zlib.decompress(bytes(mv[j:j + cs]))
                except zlib.error:
                    code = None
                if code is not None and len(code) == un and b"DXBC" in code:
                    yield j - 12, code
                    i = j + cs
                    continue
        i = j + 1


# FString in raw bytes (global shader cache) or FName refs (material proxy archive)
_FSTR = re.compile(rb"([\x03-\xff])\x00\x00\x00([A-Za-z_][\x20-\x7e]{1,254}?)\x00")


def fstrings_in(buf):
    out = []
    for m in _FSTR.finditer(buf):
        if m.group(1)[0] == len(m.group(2)) + 1:
            out.append(m.group(2).decode("latin-1"))
    return out


def is_shader_type_name(s):
    if s in ("None", "Material"):
        return False
    if s.endswith("Parameters") or s.startswith("FMaterialUniformExpression"):
        return False
    if "VertexFactory" in s:
        return False
    return s[0] in "TF" and len(s) > 3


def fnames_in(buf, names):
    """Find 8-byte FName references (index into `names`, number 0) in buf."""
    out = []
    n = len(names)
    for k in range(0, len(buf) - 7):
        idx, num = struct.unpack_from("<iI", buf, k)
        if 0 <= idx < n and num == 0 and idx > 0:
            out.append((k, names[idx]))
    return out


def label_shaders(shaders, data, proxy_names=None, region_start=0):
    """Assign type_name / vertex_factory to each shader from the bytes before it."""
    prev = region_start
    for sh in shaders:
        gap = bytes(data[prev:sh.offset])
        if proxy_names:
            refs = fnames_in(gap, proxy_names)
            vf = next((n for _, n in refs if "VertexFactory" in n), None)
            st = next((n for _, n in refs if is_shader_type_name(n)), None)
        else:
            strs = fstrings_in(gap)
            vf = next((s for s in strs if "VertexFactory" in s), None)
            st = next((s for s in strs if is_shader_type_name(s)), None)
        sh.type_name = st
        sh.vertex_factory = vf
        prev = sh.offset + 12 + 1
        # skip the compressed bytes: compressed size is stored before the zlib data
        cs = struct.unpack_from("<I", data, sh.offset + 8)[0]
        prev = sh.offset + 12 + cs


class UENameProvider(dx.NameProvider):
    """Names registers using UE uniform buffer names and resource tables."""

    MATERIAL_MEMBERS = None

    def __init__(self, shader, material=None):
        self.sh = shader
        self.mat = material
        self.tex = shader.bindings("texture")
        self.smp = shader.bindings("sampler")
        self.srv = shader.bindings("srv")
        self.ubn = shader.ub_names

    def annotate(self, line):
        """Return a trailing comment naming the material parameters used on a line."""
        if self.mat is None or "Material" not in self.ubn:
            return None
        cbname = self.cbuffer_name(self.ubn.index("Material"))
        names = []
        for m in re.finditer(r"\b%s\[(\d+)\]\.([xyzw]+)" % re.escape(cbname), line):
            idx = int(m.group(1))
            for ch in dict.fromkeys(m.group(2)):
                n = self.mat.cb_component_name(idx, "xyzw".index(ch))
                if n and n not in names:
                    names.append(n)
        for m in re.finditer(r"\b(Material_[ts]\d+)\b", line):
            slot = int(re.sub(r"\D", "", m.group(1).split("_")[-1]))
            c = self.resource_comment(slot) if "_t" in m.group(1) else self.sampler_comment(slot)
            if c:
                c = re.sub(r"^Material\.", "", c)
                if c not in names:
                    names.append(c)
        return ", ".join(names) if names else None

    def _ub(self, i):
        if i < len(self.ubn):
            n = self.ubn[i]
            return n if n else "Globals"
        return "UB%d" % i

    def cbuffer_name(self, slot):
        if slot < len(self.ubn):
            n = self.ubn[slot]
            return re.sub(r"\W", "_", n) if n else "cb%d" % slot
        return "cb%d" % slot

    def cbuffer_comment(self, slot, index):
        if self.mat is not None and slot < len(self.ubn) and self.ubn[slot] == "Material":
            return self.mat.describe_cb_index(index)
        return None

    def _res(self, ub, res):
        ubname = self._ub(ub)
        if ubname == "Material" and self.mat is not None:
            return self.mat.describe_resource(res)
        return "%s.Resource%d" % (ubname, res)

    def resource_name(self, slot):
        if slot in self.tex:
            ub, res = self.tex[slot]
            return re.sub(r"\W", "_", "%s_t%d" % (self._ub(ub), slot))
        if slot in self.srv:
            ub, res = self.srv[slot]
            return re.sub(r"\W", "_", "%s_t%d" % (self._ub(ub), slot))
        return "t%d" % slot

    def resource_comment(self, slot):
        b = self.tex.get(slot) or self.srv.get(slot)
        if b:
            return self._res(*b)
        return None

    def sampler_name(self, slot):
        if slot in self.smp:
            ub, res = self.smp[slot]
            return re.sub(r"\W", "_", "%s_s%d" % (self._ub(ub), slot))
        return "s%d" % slot

    def sampler_comment(self, slot):
        b = self.smp.get(slot)
        if b:
            return self._res(*b)
        return None


def describe(sh, extra=None):
    lines = []
    lines.append("Shader type    : %s" % (sh.type_name or "?"))
    if sh.vertex_factory:
        lines.append("Vertex factory : %s" % sh.vertex_factory)
    lines.append("Frequency      : %s (%s)" % (sh.frequency, sh.profile))
    if sh.ub_names:
        lines.append("Uniform buffers: %s" % ", ".join("b%d=%s" % (i, n or "$Globals") for i, n in enumerate(sh.ub_names)))
    if extra:
        lines += extra
    return "\n".join(lines)
