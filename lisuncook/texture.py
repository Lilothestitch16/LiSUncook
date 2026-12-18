"""Cooked texture reader (UTexture2D, TextureCube, LightMap/ShadowMap textures, Volume).

Writes the original compressed mips as a .dds (bit-exact, no recompression) plus an
importable image: .png for 8-bit formats (BC5 normal maps get their Z rebuilt) and
Radiance .hdr for float formats. Decoding of BC1-BC7 uses Pillow (pip install pillow).
"""
import io
import struct
import zlib

import numpy as np

from .archive import ParseError
from .properties import read_properties

TEXTURE_CLASSES = {"Texture2D", "TextureCube", "LightMapTexture2D", "ShadowMapTexture2D",
                   "LightMapVirtualTexture2D", "VolumeTexture", "Texture2DDynamic", "TextureLightProfile",
                   "VirtualTexture2D"}

# EPixelFormat name -> (dxgi format, block bytes, block size, legacy fourcc)
FORMATS = {
    "PF_DXT1": (71, 8, 4, b"DXT1"),
    "PF_DXT3": (74, 16, 4, b"DXT3"),
    "PF_DXT5": (77, 16, 4, b"DXT5"),
    "PF_BC4": (80, 8, 4, b"ATI1"),
    "PF_BC5": (83, 16, 4, b"ATI2"),
    "PF_BC6H": (95, 16, 4, None),
    "PF_BC7": (98, 16, 4, None),
    "PF_B8G8R8A8": (87, 4, 1, None),
    "PF_R8G8B8A8": (28, 4, 1, None),
    "PF_A8R8G8B8": (87, 4, 1, None),
    "PF_G8": (61, 1, 1, None),
    "PF_A8": (65, 1, 1, None),
    "PF_L8": (61, 1, 1, None),
    "PF_R8": (61, 1, 1, None),
    "PF_G16": (56, 2, 1, None),
    "PF_R16F": (54, 2, 1, None),
    "PF_R32_FLOAT": (41, 4, 1, None),
    "PF_G16R16": (35, 4, 1, None),
    "PF_G16R16F": (34, 4, 1, None),
    "PF_V8U8": (51, 2, 1, None),
    "PF_R8G8": (49, 2, 1, None),
    "PF_FloatRGBA": (10, 8, 1, struct.pack("<I", 113)),
    "PF_A16B16G16R16": (11, 8, 1, None),
    "PF_A32B32G32R32F": (2, 16, 1, struct.pack("<I", 116)),
    "PF_FloatR11G11B10": (26, 4, 1, None),
    "PF_A2B10G10R10": (24, 4, 1, None),
}
HDR_FORMATS = {"PF_BC6H", "PF_FloatRGBA", "PF_A32B32G32R32F", "PF_R16F", "PF_R32_FLOAT",
               "PF_FloatR11G11B10", "PF_G16R16F"}

BULK_INLINE_FLAGS = 0x40
BULK_END_OF_FILE = 0x01
BULK_ZLIB = 0x02
BULK_UNUSED = 0x20
BULK_SEPARATE = 0x100
BULK_OPTIONAL = 0x800
BULK_SIZE64 = 0x2000


class Mip:
    __slots__ = ("width", "height", "depth", "flags", "size", "offset", "data")


class Texture:
    def __init__(self, name, cls):
        self.name = name
        self.cls = cls
        self.width = self.height = 0
        self.slices = 1
        self.cube = False
        self.pixel_format = None
        self.mips = []
        self.props = {}
        self.notes = []

    def info(self):
        p = self.props
        keep = ("CompressionSettings", "SRGB", "LODGroup", "Filter", "AddressX", "AddressY", "AddressZ",
                "NeverStream", "LODBias", "MipGenSettings", "bPreserveBorder", "bFlipGreenChannel",
                "AdjustBrightness", "AdjustBrightnessCurve", "AdjustVibrance", "AdjustSaturation",
                "AdjustRGBCurve", "AdjustHue", "AdjustMinAlpha", "AdjustMaxAlpha", "CompressionNoAlpha",
                "DeferCompression", "LossyCompressionAmount", "MaxTextureSize", "bUseLegacyGamma",
                "Downscale", "PowerOfTwoMode", "PaddingColor", "VirtualTextureStreaming", "CompositeTexture",
                "CompositeTextureMode", "CompositePower", "bNoTiling", "bChromaKeyTexture")
        return {"Name": self.name, "Class": self.cls, "Width": self.width, "Height": self.height,
                "Slices": self.slices, "Cube": self.cube, "PixelFormat": self.pixel_format,
                "Mips": [{"Width": m.width, "Height": m.height, "Available": m.data is not None} for m in self.mips],
                "Settings": {k: p[k] for k in keep if k in p}, "Notes": self.notes}


def _read_bulk(r, pkg):
    flags = r.u32()
    if flags & BULK_SIZE64:
        count = r.i64()
        size = r.i64()
    else:
        count = r.i32()
        size = r.i32()
    offset = r.i64()
    data = None
    if flags & BULK_UNUSED or size <= 0:
        return flags, size, offset, None
    if not flags & BULK_END_OF_FILE and not flags & (BULK_SEPARATE | BULK_OPTIONAL):
        data = bytes(r.data[r.pos:r.pos + size])
        r.skip(size)
    return flags, size, offset, data


def _mip_size(fmt, w, h, d=1):
    _, bb, bs, _ = FORMATS[fmt]
    return max(1, (w + bs - 1) // bs) * max(1, (h + bs - 1) // bs) * bb * d


def _read_platform_data(r, pkg, tex):
    tex.width = r.i32()
    tex.height = r.i32()
    packed = r.u32()
    tex.cube = bool(packed & 0x80000000)
    tex.slices = packed & 0x3FFFFFFF or 1
    if tex.slices == 6 and tex.cls == "TextureCube":
        tex.cube = True
    has_opt = bool(packed & 0x40000000)
    fmt = r.fstring()
    if has_opt:
        r.u32()
        r.u32()
    tex.pixel_format = fmt
    r.i32()                               # FirstMipToSerialize
    nm = r.i32()
    if not 0 < nm <= 20:
        raise ParseError("bad mip count %d" % nm)
    for _ in range(nm):
        m = Mip()
        r.u32()                           # bCooked
        m.flags, m.size, m.offset, m.data = _read_bulk(r, pkg)
        m.width, m.height, m.depth = r.i32(), r.i32(), r.i32()
        tex.mips.append(m)
    # payloads stored outside the export
    sep = [m for m in tex.mips if m.data is None and m.flags & (BULK_SEPARATE | BULK_OPTIONAL) and m.size > 0]
    for kind in (BULK_SEPARATE, BULK_OPTIONAL):
        group = [m for m in sep if m.flags & kind and (kind == BULK_OPTIONAL or not m.flags & BULK_OPTIONAL)]
        blob = pkg.uptnl if kind == BULK_OPTIONAL else pkg.ubulk
        if not group or blob is None:
            continue
        lo = min(m.offset for m in group)
        hi = max(m.offset + m.size for m in group)
        for base in (0, pkg.bulk_data_start, lo):
            if 0 <= lo - base and hi - base <= len(blob):
                for m in group:
                    m.data = bytes(blob[m.offset - base:m.offset - base + m.size])
                break
    for m in tex.mips:
        if m.data is None and m.flags & BULK_END_OF_FILE and not m.flags & (BULK_SEPARATE | BULK_OPTIONAL):
            b = pkg.bulk_bytes(m.offset, m.size, m.flags)
            m.data = bytes(b) if b is not None else None
        if m.data is not None and m.flags & BULK_ZLIB:
            try:
                m.data = _ue_zlib(m.data)
            except Exception:
                m.data = None
    # optional virtual-texture flag (4.23+)
    save = r.pos
    try:
        if r.u32() not in (0, 1):
            r.pos = save
    except ParseError:
        r.pos = save


def _ue_zlib(data):
    """FArchive::SerializeCompressed chunked zlib payload."""
    tag, chunk = struct.unpack_from("<qq", data, 0)
    comp, uncomp = struct.unpack_from("<qq", data, 16)
    pos = 32
    sizes = []
    total = 0
    while total < uncomp:
        c, u = struct.unpack_from("<qq", data, pos)
        pos += 16
        sizes.append(c)
        total += u
    out = bytearray()
    for c in sizes:
        out += zlib.decompress(data[pos:pos + c])
        pos += c
    return bytes(out)


def read_texture(pkg, exp):
    r, end = pkg.export_reader(exp)
    tex = Texture(str(exp.name), pkg.class_name(exp))
    tex.props = read_properties(r)
    r.u32()                               # UObject guid flag
    r.u8(); r.u8()                        # UTexture strip flags
    r.u8(); r.u8()                        # UTexture2D strip flags
    cooked = r.u32()
    if not cooked:
        tex.notes.append("not cooked")
        return tex
    fmt_name = r.fname()
    while str(fmt_name) != "None":
        start = r.pos
        skip = r.i64()
        hi = r.pos
        if not (hi < skip <= len(r.data) + pkg.total_header_size + 16):
            r.pos = start
            skip = r.i32()
        tex.pixel_format = str(fmt_name)
        _read_platform_data(r, pkg, tex)
        if tex.mips:
            break                         # first (best) platform format is enough
        fmt_name = r.fname()
    return tex


# ---------------------------------------------------------------------------
# DDS writer
def _dds_header(fmt, w, h, mips, cube=False, depth=1):
    dxgi, bb, bs, fourcc = FORMATS[fmt]
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000
    pitch = _mip_size(fmt, w, h)
    flags |= 0x80000 if bs > 1 else 0x8
    if bs == 1:
        pitch = w * bb
    caps = 0x1000 | (0x8 | 0x400000 if mips > 1 else 0)
    caps2 = 0
    if cube:
        caps |= 0x8
        caps2 = 0x200 | 0xFC00
    if depth > 1:
        flags |= 0x800000
        caps2 |= 0x200000
    use_dx10 = False
    if fmt in ("PF_B8G8R8A8", "PF_A8R8G8B8"):
        pf = struct.pack("<II4s5I", 32, 0x41, b"\0\0\0\0", 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    elif fmt in ("PF_G8", "PF_L8", "PF_R8"):
        pf = struct.pack("<II4s5I", 32, 0x20000, b"\0\0\0\0", 8, 0xFF, 0, 0, 0)
    elif fourcc is None:
        use_dx10 = True
        pf = struct.pack("<II4s5I", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    else:
        pf = struct.pack("<II4s5I", 32, 0x4, fourcc, 0, 0, 0, 0, 0)
    hdr = struct.pack("<4sIIIIIII", b"DDS ", 124, flags, h, w, pitch, depth if depth > 1 else 0, mips)
    hdr += b"\x00" * 44 + pf + struct.pack("<IIIII", caps, caps2, 0, 0, 0)
    if use_dx10:
        dim = 4 if depth > 1 else 3
        hdr += struct.pack("<IIIII", dxgi, dim, 0x4 if cube else 0, 6 if cube else 1, 0)
    return hdr


def to_dds(tex, top_only=False):
    fmt = tex.pixel_format
    if fmt not in FORMATS:
        return None
    mips = []
    for m in tex.mips:
        if m.data is None:
            if mips:
                break
            continue
        mips.append(m)
        if top_only:
            break
    if not mips:
        return None
    # keep only a contiguous chain with consistent sizes
    chain = [mips[0]]
    for m in mips[1:]:
        if m.width == max(1, chain[-1].width // 2) or m.height == max(1, chain[-1].height // 2):
            chain.append(m)
        else:
            break
    faces = 6 if tex.cube else 1
    hdr = _dds_header(fmt, chain[0].width, chain[0].height, len(chain), tex.cube,
                      chain[0].depth if tex.cls == "VolumeTexture" else 1)
    body = bytearray()
    if faces == 1:
        for m in chain:
            body += m.data
    else:
        # UE stores mip-major (all faces per mip); DDS wants face-major
        for f in range(faces):
            for m in chain:
                sz = len(m.data) // faces
                body += m.data[f * sz:(f + 1) * sz]
    return hdr + bytes(body), chain


# ---------------------------------------------------------------------------
# Decoding to an importable image
def _half(a):
    return a.view(np.float16).astype(np.float32)


def decode_top(tex):
    """Return ('ldr', PIL.Image) or ('hdr', float32 HxWx3 array) for the top available mip, faces stacked."""
    res = to_dds(tex, top_only=True)
    if res is None:
        return None
    dds, chain = res
    m = chain[0]
    fmt = tex.pixel_format
    w, h = m.width, m.height
    faces = 6 if tex.cube else max(1, m.depth if tex.cls == "VolumeTexture" else 1)
    raw = np.frombuffer(m.data, dtype=np.uint8)
    per = len(raw) // faces
    imgs = []
    for f in range(faces):
        a = raw[f * per:(f + 1) * per]
        imgs.append(_decode_plane(fmt, a, w, h))
    if any(i is None for i in imgs):
        return None
    kind = imgs[0][0]
    if kind == "hdr":
        return "hdr", np.concatenate([i[1] for i in imgs], axis=0)
    from PIL import Image
    if len(imgs) == 1:
        return "ldr", imgs[0][1]
    W = imgs[0][1].width
    out = Image.new(imgs[0][1].mode, (W, imgs[0][1].height * len(imgs)))
    for k, (_, im) in enumerate(imgs):
        out.paste(im, (0, k * im.height))
    return "ldr", out


def _decode_plane(fmt, a, w, h):
    from PIL import Image
    if fmt in ("PF_DXT1", "PF_DXT3", "PF_DXT5", "PF_BC4", "PF_BC5", "PF_BC7", "PF_BC6H"):
        bw, bh = (w + 3) // 4 * 4, (h + 3) // 4 * 4
        need = _mip_size(fmt, w, h)
        data = bytes(a[:need])
        try:
            im = Image.open(io.BytesIO(_dds_header(fmt, w, h, 1) + data))
            im.load()
        except Exception:
            return None
        if fmt == "PF_BC5":
            rg = np.asarray(im.convert("RGB"), dtype=np.float32)[..., :2] / 255.0 * 2.0 - 1.0
            z = np.sqrt(np.clip(1.0 - (rg ** 2).sum(-1), 0.0, 1.0))
            rgb = np.concatenate([rg, z[..., None]], -1) * 0.5 + 0.5
            im = Image.fromarray(np.round(rgb * 255).astype(np.uint8), "RGB")
        elif fmt == "PF_BC4":
            im = im.convert("L")
        elif fmt == "PF_BC6H":
            return "hdr", np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        return "ldr", im.crop((0, 0, w, h)) if (bw, bh) != (w, h) else im
    n = w * h
    if fmt in ("PF_B8G8R8A8", "PF_A8R8G8B8"):
        p = a[:n * 4].reshape(h, w, 4)[..., [2, 1, 0, 3]]
        return "ldr", Image.fromarray(np.ascontiguousarray(p), "RGBA")
    if fmt == "PF_R8G8B8A8":
        return "ldr", Image.fromarray(np.ascontiguousarray(a[:n * 4].reshape(h, w, 4)), "RGBA")
    if fmt in ("PF_G8", "PF_L8", "PF_R8", "PF_A8"):
        return "ldr", Image.fromarray(np.ascontiguousarray(a[:n].reshape(h, w)), "L")
    if fmt == "PF_G16":
        v = a[:n * 2].view("<u2").reshape(h, w)
        return "ldr", Image.fromarray(np.ascontiguousarray(v.astype(np.uint16)), "I;16")
    if fmt in ("PF_V8U8", "PF_R8G8"):
        v = a[:n * 2].reshape(h, w, 2)
        if fmt == "PF_V8U8":
            v = (v.view(np.int8).astype(np.int16) + 128).astype(np.uint8)
        rgb = np.concatenate([v, np.zeros((h, w, 1), np.uint8)], -1)
        return "ldr", Image.fromarray(np.ascontiguousarray(rgb), "RGB")
    if fmt == "PF_FloatRGBA":
        return "hdr", _half(np.ascontiguousarray(a[:n * 8])).reshape(h, w, 4)[..., :3]
    if fmt == "PF_A32B32G32R32F":
        return "hdr", np.ascontiguousarray(a[:n * 16]).view("<f4").reshape(h, w, 4)[..., :3].copy()
    if fmt == "PF_R16F":
        v = _half(np.ascontiguousarray(a[:n * 2])).reshape(h, w, 1)
        return "hdr", np.repeat(v, 3, -1)
    if fmt == "PF_R32_FLOAT":
        v = np.ascontiguousarray(a[:n * 4]).view("<f4").reshape(h, w, 1)
        return "hdr", np.repeat(v, 3, -1)
    if fmt == "PF_FloatR11G11B10":
        v = np.ascontiguousarray(a[:n * 4]).view("<u4").reshape(h, w)
        def f11(x, mbits):
            e = (x >> mbits) & 0x1F
            mnt = x & ((1 << mbits) - 1)
            return np.where(e == 0, mnt / float(1 << mbits) * 2.0 ** -14,
                            (1 + mnt / float(1 << mbits)) * 2.0 ** (e.astype(np.float64) - 15)).astype(np.float32)
        return "hdr", np.stack([f11(v & 0x7FF, 6), f11((v >> 11) & 0x7FF, 6), f11((v >> 22) & 0x3FF, 5)], -1)
    return None


def write_hdr(path, rgb):
    """Radiance RGBE (.hdr), flat scanlines."""
    rgb = np.maximum(np.nan_to_num(np.asarray(rgb, dtype=np.float32), nan=0.0, posinf=65504.0), 0.0)
    h, w = rgb.shape[:2]
    mx = rgb.max(-1)
    m, e = np.frexp(mx)
    scale = np.where(mx > 1e-32, m * 256.0 / np.where(mx > 1e-32, mx, 1.0), 0.0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(mx > 1e-32, e + 128, 0).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (h, w))
        f.write(rgbe.tobytes())


def export_texture(tex, stem, minimal=False):
    """Write <stem>.dds and <stem>.png/.hdr; return list of written files.
    minimal: only the file the Unreal import uses (.png/.hdr; .dds just for cube maps or undecodable formats)."""
    import os
    files = []
    res = to_dds(tex)
    if res is None:
        tex.notes.append("no mip data available (format %s)" % tex.pixel_format)
        return files
    dds, chain = res

    def write_dds():
        with open(stem + ".dds", "wb") as f:
            f.write(dds)
        files.insert(0, stem + ".dds")

    if not minimal or tex.cube:
        write_dds()
    if chain[0].width != tex.width or chain[0].height != tex.height:
        tex.notes.append("top %dx%d mip missing (no .ubulk?); exported %dx%d"
                         % (tex.width, tex.height, chain[0].width, chain[0].height))
    if minimal and tex.cube:
        return files
    try:
        img = decode_top(tex)
    except ImportError:
        tex.notes.append("Pillow not installed: only .dds written (pip install pillow)")
        if not files:
            write_dds()
        return files
    if img is None:
        tex.notes.append("could not decode %s to an image; use the .dds" % tex.pixel_format)
        if not files:
            write_dds()
        return files
    kind, data = img
    if kind == "hdr" and tex.pixel_format != "PF_BC6H":
        write_hdr(stem + ".hdr", data)
        files.append(stem + ".hdr")
    elif kind == "hdr":
        from PIL import Image
        Image.fromarray(np.round(np.clip(data, 0, 1) * 255).astype(np.uint8), "RGB").save(stem + ".png")
        files.append(stem + ".png")
        tex.notes.append("BC6H decoded to an 8-bit preview; import the .dds for full HDR range")
    else:
        data.save(stem + ".png")
        files.append(stem + ".png")
        if is_normal_map(tex) and not minimal:
            # Unreal normal maps are DirectX style (green = -Y); glTF/Blender/Maya expect OpenGL (+Y)
            a = np.array(data.convert("RGB"))
            a[..., 1] = 255 - a[..., 1]
            from PIL import Image
            Image.fromarray(a, "RGB").save(stem + "_GL.png")
            files.append(stem + "_GL.png")
    return files


def is_normal_map(tex):
    comp = str(tex.props.get("CompressionSettings", ""))
    return "Normalmap" in comp or tex.pixel_format == "PF_BC5"
