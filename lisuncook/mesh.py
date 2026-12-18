"""Cooked mesh readers: USkeletalMesh (+ UMorphTarget), UStaticMesh and USkeleton.

Layouts follow the UE 4.22/4.23 cooked serialization used by Life is Strange Remastered.
Every reader returns a `Mesh` with numpy arrays in Unreal space (cm, Z-up, left-handed).
"""
import numpy as np

from .archive import Reader, ParseError
from .properties import read_properties


class MeshLOD:
    def __init__(self):
        self.positions = None      # (N,3) float32
        self.normals = None        # (N,3) float32
        self.tangents = None       # (N,4) float32  (xyz + binormal sign)
        self.uvs = []              # list of (N,2) float32
        self.colors = None         # (N,4) uint8 RGBA or None
        self.indices = None        # (M,) uint32
        self.sections = []         # dicts: mat, first, tris, base_vertex, verts, bonemap
        self.bone_idx = None       # (N,K) int32 global bone index
        self.bone_w = None         # (N,K) float32 weights


class Mesh:
    def __init__(self, name, kind):
        self.name = name
        self.kind = kind           # "skeletal" | "static" | "skeleton"
        self.materials = []        # [(slot_name, object path or None)]
        self.bones = []            # [(name, parent, quat xyzw, translation, scale)]
        self.lods = []
        self.morphs = []           # [(name, {lod: (idx, dpos, dnrm)})]
        self.sockets = []          # dicts
        self.skeleton = None       # object path
        self.bounds = None
        self.notes = []

    def summary(self):
        d = {"Name": self.name, "Kind": self.kind, "Skeleton": self.skeleton,
             "Materials": [{"Slot": s, "Material": m} for s, m in self.materials],
             "Bones": [{"Name": b[0], "Parent": b[1], "Rotation": list(map(float, b[2])),
                        "Translation": list(map(float, b[3])), "Scale": list(map(float, b[4]))}
                       for b in self.bones],
             "Sockets": self.sockets, "MorphTargets": [m[0] for m in self.morphs],
             "LODs": [{"Vertices": int(len(l.positions)), "Triangles": int(len(l.indices) // 3),
                       "UVChannels": len(l.uvs), "VertexColors": l.colors is not None,
                       "Sections": [{k: v for k, v in s.items() if k != "bonemap"} for s in l.sections]}
                      for l in self.lods],
             "Notes": self.notes}
        if self.bounds:
            d["Bounds"] = self.bounds
        return d


# ---------------------------------------------------------------------------
def _bulk(r, dtype=None):
    """TResourceArray BulkSerialize: int32 element size, int32 count, data."""
    es = r.i32()
    n = r.i32()
    if es <= 0 or n < 0 or es * n > len(r.data) - r.pos:
        raise ParseError("bad bulk array (elem %d count %d) at %d" % (es, n, r.pos))
    raw = r.data[r.pos:r.pos + es * n]
    r.pos += es * n
    if dtype is None:
        return es, n, raw
    return np.frombuffer(bytes(raw), dtype=dtype).copy()


def _packed_normal(a):
    """FPackedNormal (int8 x4, 4.20+) -> float."""
    return a.astype(np.float32) / 127.0


def _strip(r):
    return r.u8(), r.u8()


def _bool(r):
    v = r.u32()
    if v > 1:
        raise ParseError("expected bool32, got %d at %d" % (v, r.pos - 4))
    return bool(v)


def _read_ref_skeleton(r):
    nb = r.i32()
    if not 0 <= nb < 5000:
        raise ParseError("bad bone count %d" % nb)
    info = [(r.fname(), r.i32()) for _ in range(nb)]
    npose = r.i32()
    poses = []
    for _ in range(npose):
        v = [r.f32() for _ in range(10)]
        poses.append((v[0:4], v[4:7], v[7:10]))
    for _ in range(r.i32()):          # NameToIndexMap
        r.fname()
        r.i32()
    bones = []
    for i, (n, p) in enumerate(info):
        q, t, s = poses[i] if i < len(poses) else ([0, 0, 0, 1], [0, 0, 0], [1, 1, 1])
        bones.append((str(n), p, q, t, s))
    return bones


_UV_NOTES = []


def _decode_static_vertex_buffer(r, nv_expected=None):
    _strip(r)
    ntc = r.u32()
    nv = r.u32()
    full_uv = r.u32()
    hi_tan = r.u32()
    if ntc > 8 or full_uv > 1 or hi_tan > 1 or (nv_expected is not None and nv != nv_expected):
        raise ParseError("bad static vertex buffer header")
    es, n, raw = _bulk(r)
    if hi_tan:
        t = np.frombuffer(bytes(raw), dtype=np.int16).reshape(n, 8).astype(np.float32) / 32767.0
    else:
        t = _packed_normal(np.frombuffer(bytes(raw), dtype=np.int8).reshape(n, 8))
    tangent_x, tangent_z = t[:, 0:4], t[:, 4:8]
    es, n2, raw = _bulk(r)
    total = es * n2
    # Some LiS meshes declare more UV channels than the buffer holds (e.g. 2 declared, 1 stored).
    # Trust the buffer: work out channels and precision from its size.
    fmt = None
    for fu in ((full_uv, not full_uv) if nv else ()):
        per = 8 if fu else 4
        if total % (nv * per) == 0 and 1 <= total // (nv * per) <= 8:
            fmt = (fu, total // (nv * per))
            break
    if fmt is None:
        raise ParseError("UV buffer of %d bytes does not fit %d vertices" % (total, nv))
    full_uv, ntc_real = fmt
    dt = np.float32 if full_uv else np.float16
    uv = np.frombuffer(bytes(raw), dtype=dt).reshape(nv, ntc_real, 2).astype(np.float32)
    uvs = [uv[:, i, :].copy() for i in range(ntc_real)]
    if ntc_real != ntc:
        _UV_NOTES.append("header declares %d UV channel(s), buffer holds %d; using %d" % (ntc, ntc_real, ntc_real))
    normals = tangent_z[:, :3]
    tangents = np.concatenate([tangent_x[:, :3], tangent_z[:, 3:4]], axis=1)
    return nv, normals, tangents, uvs


def _decode_positions(r):
    stride = r.u32()
    nv = r.u32()
    if stride != 12:
        raise ParseError("position stride %d" % stride)
    pos = _bulk(r, np.float32).reshape(-1, 3)
    if len(pos) != nv:
        raise ParseError("position count mismatch")
    return pos


def _decode_colors(r):
    _strip(r)
    stride = r.u32()
    nv = r.u32()
    if nv == 0:
        return None
    if stride != 4:
        raise ParseError("color stride %d" % stride)
    c = _bulk(r, np.uint8).reshape(-1, 4)        # FColor = B,G,R,A in memory
    return c[:, [2, 1, 0, 3]].copy()


# ---------------------------------------------------------------------------
# Skeletal mesh
def _read_skel_section(r):
    _strip(r)
    s = {"mat": r.u16(), "first": r.u32(), "tris": r.u32()}
    s["recompute_tangent"] = _bool(r)
    s["cast_shadow"] = _bool(r)
    s["base_vertex"] = r.u32()
    ncl = r.i32()                     # ClothMappingData (FMeshToMeshVertData, 64 bytes each in 4.22)
    if ncl:
        r.skip(64 * ncl)
    s["bonemap"] = [r.u16() for _ in range(r.i32())]
    s["verts"] = r.i32()
    s["max_influences"] = r.i32()
    r.i16()                           # CorrespondClothAssetIndex
    r.guid()                          # ClothingData.AssetGuid
    r.i32()                           # ClothingData.AssetLodIndex
    r.skip(4 * r.i32())              # DuplicatedVertices.DupVertData
    r.skip(8 * r.i32())              # DuplicatedVertices.DupVertIndexData
    s["disabled"] = _bool(r)
    return s


def _read_index_container(r):
    ts = r.u8()
    data = _bulk(r, np.uint16 if ts == 2 else np.uint32)
    return data.astype(np.uint32)


def _read_skel_lod(r, has_colors, cloth_hint=False):
    lod = MeshLOD()
    _strip(r)
    lod.sections = [_read_skel_section(r) for _ in range(r.i32())]
    lod.indices = _read_index_container(r)
    [r.u16() for _ in range(r.i32())]   # ActiveBoneIndices
    [r.u16() for _ in range(r.i32())]   # RequiredBones
    lod.positions = _decode_positions(r)
    nv = len(lod.positions)
    _, lod.normals, lod.tangents, lod.uvs = _decode_static_vertex_buffer(r, nv)
    # skin weights
    _strip(r)
    extra = r.u32()
    nvw = r.u32()
    es, n, raw = _bulk(r)
    k = 8 if extra else 4
    if es != 2 * k:
        k = es // 2
    w = np.frombuffer(bytes(raw), dtype=np.uint8).reshape(n, 2 * k)
    local_idx = w[:, :k].astype(np.int32)
    weights = w[:, k:].astype(np.float32) / 255.0
    if has_colors:
        lod.colors = _decode_colors(r)
    # Adjacency index buffer (present when the class strip flag is clear)
    save = r.pos
    try:
        ts = r.u8()
        if ts in (2, 4):
            _bulk(r)
        else:
            r.pos = save
    except ParseError:
        r.pos = save
    # SkinWeightProfiles (4.23): array count, normally 0
    save = r.pos
    try:
        cnt = r.i32()
        if cnt != 0:
            r.pos = save
    except ParseError:
        r.pos = save
    # local -> global bone indices per section
    gidx = np.zeros_like(local_idx)
    for s in lod.sections:
        a, b = s["base_vertex"], s["base_vertex"] + s["verts"]
        bm = np.array(s["bonemap"] or [0], dtype=np.int32)
        li = np.clip(local_idx[a:b], 0, len(bm) - 1)
        gidx[a:b] = bm[li]
    lod.bone_idx = gidx
    lod.bone_w = weights
    return lod


def read_skeletal_mesh(pkg, exp):
    r, end = pkg.export_reader(exp)
    props = read_properties(r)
    m = Mesh(str(exp.name), "skeletal")
    del _UV_NOTES[:]
    m.skeleton = props.get("Skeleton")
    r.u32()                                   # UObject: has guid
    _strip(r)
    o = [r.f32() for _ in range(3)]
    e = [r.f32() for _ in range(3)]
    rad = r.f32()
    m.bounds = {"Origin": o, "Extent": e, "Radius": rad}
    for _ in range(r.i32()):
        mat = r.obj()
        slot = r.fname()
        r.u32()                               # ImportedMaterialSlotName (stripped -> None index?)
        r.u32()
        r.u32()                               # UVChannelData: bInitialized, bOverrideDensities
        [r.f32() for _ in range(4)]
        m.materials.append((str(slot), mat))
    m.bones = _read_ref_skeleton(r)
    cooked = r.u32()
    if not cooked:
        m.notes.append("Mesh is not cooked (no render data)")
        return m, props
    lod_infos = props.get("LODInfo") or []
    nl = r.i32()
    for i in range(nl):
        has_col = bool(lod_infos[i].get("bHasPerLODVertexColors")) if i < len(lod_infos) else False
        try:
            m.lods.append(_read_skel_lod(r, has_col or bool(props.get("bHasVertexColors"))))
        except ParseError as ex:
            m.notes.append("LOD%d could not be read: %s" % (i, ex))
            break
    m.notes += sorted(set(_UV_NOTES))
    # morph targets
    for ref in props.get("MorphTargets") or []:
        mexp = _export_by_ref(pkg, ref)
        if mexp is not None:
            try:
                m.morphs.append(read_morph_target(pkg, mexp))
            except ParseError as ex:
                m.notes.append("Morph %s: %s" % (mexp.name, ex))
    for ref in props.get("Sockets") or []:
        sexp = _export_by_ref(pkg, ref)
        if sexp is not None:
            m.sockets.append(_socket(pkg, sexp))
    return m, props


def read_morph_target(pkg, exp):
    r, end = pkg.export_reader(exp)
    read_properties(r)
    r.u32()
    _strip(r)
    lods = {}
    for li in range(r.i32()):
        n = r.i32()
        raw = np.frombuffer(bytes(r.data[r.pos:r.pos + 28 * n]), dtype=np.uint8).reshape(n, 28)
        r.skip(28 * n)
        f = raw[:, :24].copy().view(np.float32).reshape(n, 6)
        idx = raw[:, 24:28].copy().view(np.uint32).reshape(n)
        r.i32()                                 # NumBaseMeshVerts
        [r.i32() for _ in range(r.i32())]       # SectionIndices
        r.u32()                                 # bGeneratedByEngine
        lods[li] = (idx, f[:, 0:3], f[:, 3:6])
    return str(exp.name), lods


def _export_by_ref(pkg, ref):
    if not isinstance(ref, str):
        return None
    inner = ref.split("'")[1] if "'" in ref else ref
    name = inner.split(":")[-1].split(".")[-1]
    for e in pkg.exports:
        if str(e.name) == name:
            return e
    return None


def _socket(pkg, exp):
    r, end = pkg.export_reader(exp)
    p = read_properties(r)
    d = {"Name": str(p.get("SocketName", exp.name)), "Bone": str(p.get("BoneName", "None"))}
    for k, key in (("RelativeLocation", "Location"), ("RelativeRotation", "Rotation"), ("RelativeScale", "Scale")):
        if k in p:
            d[key] = p[k]
    return d


# ---------------------------------------------------------------------------
# Skeleton asset
def read_skeleton(pkg, exp):
    r, end = pkg.export_reader(exp)
    props = read_properties(r)
    m = Mesh(str(exp.name), "skeleton")
    r.u32()
    m.bones = _read_ref_skeleton(r)
    for ref in props.get("Sockets") or []:
        sexp = _export_by_ref(pkg, ref)
        if sexp is not None:
            m.sockets.append(_socket(pkg, sexp))
    vb = props.get("VirtualBones")
    if vb:
        m.notes.append("Virtual bones: %s" % vb)
    return m, props


# ---------------------------------------------------------------------------
# Static mesh
def _read_static_sections(r, size):
    secs = []
    for _ in range(r.i32()):
        s = {"mat": r.i32(), "first": r.i32(), "tris": r.i32(), "min_vertex": r.i32(), "max_vertex": r.i32()}
        flags = [r.u32() for _ in range((size - 20) // 4)]
        if any(f > 1 for f in flags):
            raise ParseError("section flags")
        s["collision"], s["cast_shadow"] = bool(flags[0]), bool(flags[1])
        s["base_vertex"] = 0
        s["verts"] = s["max_vertex"] - s["min_vertex"] + 1
        secs.append(s)
    return secs


def _read_static_lod(r, layout):
    sec_size, lod_flags = layout
    lod = MeshLOD()
    _, class_flags = _strip(r)
    nsec = r.i32()
    if not 0 < nsec < 1000:
        raise ParseError("section count %d" % nsec)
    r.pos -= 4
    lod.sections = _read_static_sections(r, sec_size)
    r.f32()                                     # MaxDeviation
    if lod_flags:
        cooked_out = _bool(r)
        inlined = _bool(r)
        if cooked_out or not inlined:
            raise ParseError("LOD streamed out of the package (not inline)")
    lod.positions = _decode_positions(r)
    nv = len(lod.positions)
    _, lod.normals, lod.tangents, lod.uvs = _decode_static_vertex_buffer(r, nv)
    lod.colors = _decode_colors(r)
    b32 = _bool(r)
    es, n, raw = _bulk(r)
    lod.indices = np.frombuffer(bytes(raw), dtype=np.uint32 if b32 else np.uint16).astype(np.uint32)
    for s in lod.sections:
        if s["first"] + 3 * s["tris"] > len(lod.indices) or s["max_vertex"] >= nv:
            raise ParseError("section range")
    # remaining buffers (needed to reach the next LOD)
    def ib():
        _bool(r)
        _bulk(r)
    if not class_flags & 4:
        ib()                                    # ReversedIndexBuffer
    ib()                                        # DepthOnlyIndexBuffer
    if not class_flags & 4:
        ib()                                    # ReversedDepthOnlyIndexBuffer
    if not class_flags & 1:
        ib()                                    # AdjacencyIndexBuffer
    # AreaWeightedSectionSamplers + AreaWeightedSampler
    for _ in range(len(lod.sections) + 1):
        r.skip(4 * r.i32())
        r.skip(4 * r.i32())
        r.f32()
    return lod


STATIC_LAYOUTS = [(32, True), (32, False), (28, False), (36, True), (28, True), (36, False)]


def read_static_mesh(pkg, exp):
    r, end = pkg.export_reader(exp)
    props = read_properties(r)
    m = Mesh(str(exp.name), "static")
    del _UV_NOTES[:]
    r.u32()
    _strip(r)
    cooked = _bool(r)
    r.i32()                                     # BodySetup
    r.i32()                                     # NavCollision
    r.guid()                                    # LightingGuid
    sockets = [r.i32() for _ in range(r.i32())]
    for si in sockets:
        if si > 0:
            m.sockets.append(_socket(pkg, pkg.exports[si - 1]))
    for sm in props.get("StaticMaterials") or []:
        m.materials.append((str(sm.get("MaterialSlotName", "None")), sm.get("MaterialInterface")))
    if not cooked:
        m.notes.append("Mesh is not cooked (no render data)")
        return m, props
    nl = r.i32()
    start = r.pos
    layout = None
    for lay in STATIC_LAYOUTS:
        r.pos = start
        try:
            lod = _read_static_lod(r, lay)
        except (ParseError, ValueError, IndexError):
            continue
        layout = lay
        m.lods.append(lod)
        break
    if layout is None:
        d = bytes(r.data[start:start + 256])
        raise ParseError("static mesh render data layout not recognised (%d LODs). Bytes at the LOD start "
                         "(offset %d):\n%s" % (nl, start, "\n".join(d[i:i + 32].hex(" ") for i in range(0, len(d), 32))))
    for i in range(1, nl):
        try:
            m.lods.append(_read_static_lod(r, layout))
        except (ParseError, ValueError, IndexError) as ex:
            m.notes.append("LOD%d could not be read: %s" % (i, ex))
            break
    m.notes += sorted(set(_UV_NOTES))
    if not m.materials:
        nmat = 1 + max([s["mat"] for l in m.lods for s in l.sections] or [0])
        m.materials = [("Material_%d" % i, None) for i in range(nmat)]
    return m, props


MESH_CLASSES = {"SkeletalMesh": read_skeletal_mesh, "StaticMesh": read_static_mesh,
                "Skeleton": read_skeleton, "DestructibleMesh": read_skeletal_mesh}


# ---------------------------------------------------------------------------
# Transform helpers (Unreal space)
def quat_to_mat(q):
    x, y, z, w = [float(v) for v in q]
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n > 0 else 0.0
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def local_matrix(bone):
    _, _, q, t, s = bone
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q) * np.array(s, dtype=float)[None, :]
    M[:3, 3] = t
    return M


def global_matrices(bones):
    G = []
    for b in bones:
        L = local_matrix(b)
        G.append(G[b[1]] @ L if 0 <= b[1] < len(G) else L)
    return G
