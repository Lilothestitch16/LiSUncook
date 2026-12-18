"""Binary FBX 7.4 writer (and a small reader used for self-checks).

Meshes are written the way Unreal's own FBX exporter writes them: Z-up, right-handed,
-Y front, centimetres, Unreal Y negated and V flipped, so the importer in UE 4.23 round-trips
them without any rotation or scale options.
"""
import math
import struct
import zlib

import numpy as np

from .mesh import global_matrices

_FILE_ID = b"\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1"
_TIME_ID = "1970-01-01 10:00:00:000"
_FOOT_ID = b"\xfa\xbc\xab\x09\xd0\xc8\xd4\x66\xb1\x76\xfb\x83\x1c\xf7\x26\x7e"
_FOOT_END = b"\xf8\x5a\x8c\x6a\xde\xf5\xd9\x7e\xec\xe9\x0c\xe3\x75\x8f\x29\x0b"
VERSION = 7400


# ---------------------------------------------------------------------------
class Node:
    __slots__ = ("name", "props", "children")

    def __init__(self, name, *props):
        self.name = name
        self.props = list(props)
        self.children = []

    def add(self, name, *props):
        n = Node(name, *props)
        self.children.append(n)
        return n


class I32(int):
    pass


class I64(int):
    pass


class F64(float):
    pass


class Raw(bytes):
    pass


def _arr(code, a):
    return ("arr", code, a)


def darr(a):
    return _arr("d", np.ascontiguousarray(a, dtype="<f8").ravel())


def iarr(a):
    return _arr("i", np.ascontiguousarray(a, dtype="<i4").ravel())


def larr(a):
    return _arr("l", np.ascontiguousarray(a, dtype="<i8").ravel())


def _prop(p):
    if isinstance(p, tuple) and p[0] == "arr":
        code, a = p[1], p[2]
        raw = a.tobytes()
        if len(raw) > 128:
            comp = zlib.compress(raw, 1)
            return code.encode() + struct.pack("<III", len(a), 1, len(comp)) + comp
        return code.encode() + struct.pack("<III", len(a), 0, len(raw)) + raw
    if isinstance(p, bool):
        return b"C" + (b"\x01" if p else b"\x00")
    if isinstance(p, I64):
        return b"L" + struct.pack("<q", p)
    if isinstance(p, I32):
        return b"I" + struct.pack("<i", p)
    if isinstance(p, int):
        return b"I" + struct.pack("<i", p) if -2 ** 31 <= p < 2 ** 31 else b"L" + struct.pack("<q", p)
    if isinstance(p, float):
        return b"D" + struct.pack("<d", p)
    if isinstance(p, Raw):
        return b"R" + struct.pack("<I", len(p)) + bytes(p)
    if isinstance(p, (bytes, bytearray)):
        return b"S" + struct.pack("<I", len(p)) + bytes(p)
    if isinstance(p, str):
        b = p.encode("utf-8")
        return b"S" + struct.pack("<I", len(b)) + b
    raise TypeError("unsupported FBX property %r" % (p,))


_SENTINEL = b"\x00" * 13


def _encode(node, out, offset):
    props = b"".join(_prop(p) for p in node.props)
    name = node.name.encode("ascii")
    head_len = 13 + len(name)
    body = bytearray()
    pos = offset + head_len + len(props)
    for c in node.children:
        enc = _encode(c, None, pos)
        body += enc
        pos += len(enc)
    if node.children or not node.props:
        body += _SENTINEL
    end = offset + head_len + len(props) + len(body)
    rec = struct.pack("<IIIB", end, len(node.props), len(props), len(name)) + name + props + bytes(body)
    return rec


def write(path, roots):
    out = bytearray(b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", VERSION))
    for n in roots:
        out += _encode(n, None, len(out))
    out += _SENTINEL
    out += _FOOT_ID + b"\x00" * 4
    pad = ((len(out) + 15) & ~15) - len(out)
    out += b"\x00" * (pad or 16)
    out += struct.pack("<I", VERSION) + b"\x00" * 120 + _FOOT_END
    with open(path, "wb") as f:
        f.write(out)
    return len(out)


# ---------------------------------------------------------------------------
# Reader (for verification and tests)
def read(path_or_bytes):
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    assert data[:21] == b"Kaydara FBX Binary  \x00", "not a binary FBX"
    ver = struct.unpack_from("<I", data, 23)[0]
    pos = 27
    roots = []

    def rprop(p):
        t = chr(data[p]); p += 1
        if t in "YCIFDL":
            fmt = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}[t]
            return struct.unpack_from(fmt, data, p)[0], p + struct.calcsize(fmt)
        if t in "fdlib":
            n, enc, clen = struct.unpack_from("<III", data, p); p += 12
            raw = data[p:p + clen]; p += clen
            if enc:
                raw = zlib.decompress(raw)
            dt = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "?"}[t]
            a = np.frombuffer(raw, dtype=dt)
            assert len(a) == n
            return a, p
        if t in "SR":
            n = struct.unpack_from("<I", data, p)[0]; p += 4
            v = bytes(data[p:p + n]); p += n
            return (v.decode("utf-8", "replace") if t == "S" else v), p
        raise ValueError("bad prop type %r at %d" % (t, p - 1))

    def rnode(p):
        end, nprops, plen, nlen = struct.unpack_from("<IIIB", data, p)
        if end == 0:
            return None, p + 13
        name = data[p + 13:p + 13 + nlen].decode("ascii")
        q = p + 13 + nlen
        n = Node(name)
        for _ in range(nprops):
            v, q = rprop(q)
            n.props.append(v)
        assert q == p + 13 + nlen + plen
        while q < end:
            c, q = rnode(q)
            if c is None:
                break
            n.children.append(c)
        assert q == end, "node %s end mismatch %d != %d" % (name, q, end)
        return n, end

    while True:
        n, pos = rnode(pos)
        if n is None:
            break
        roots.append(n)
    assert data[pos:pos + 16] == _FOOT_ID
    return ver, roots


def find(nodes, name):
    return [n for n in nodes if n.name == name]


# ---------------------------------------------------------------------------
# Unreal -> FBX space
_S = np.diag([1.0, -1.0, 1.0, 1.0])


def _to_fbx_vec(v):
    v = np.array(v, dtype=np.float64)
    v[..., 1] *= -1
    return v


def _euler_xyz(R):
    """FBX eEulerXYZ: R = Rz * Ry * Rx; returns degrees."""
    sy = -R[2, 0]
    sy = max(-1.0, min(1.0, sy))
    b = math.asin(sy)
    if abs(sy) < 0.999999:
        a = math.atan2(R[2, 1], R[2, 2])
        c = math.atan2(R[1, 0], R[0, 0])
    else:
        a = math.atan2(-R[1, 2], R[1, 1])
        c = 0.0
    return [math.degrees(a), math.degrees(b), math.degrees(c)]


def _decompose(M):
    t = M[:3, 3].copy()
    A = M[:3, :3]
    s = np.linalg.norm(A, axis=0)
    s[s == 0] = 1.0
    R = A / s[None, :]
    if np.linalg.det(R) < 0:
        s[0] = -s[0]
        R[:, 0] = -R[:, 0]
    return t, _euler_xyz(R), s


def _mat16(M):
    return darr(M.T.ravel())


def _p70(parent, entries):
    p = parent.add("Properties70")
    for e in entries:
        p.add("P", *e)
    return p


class _Ids:
    def __init__(self):
        self.n = 1000000

    def __call__(self):
        self.n += 1
        return I64(self.n)


def _name(n, cls):
    return n.encode("utf-8") + b"\x00\x01" + cls.encode("ascii")


def _header(roots, creator):
    h = Node("FBXHeaderExtension")
    h.add("FBXHeaderVersion", I32(1003))
    h.add("FBXVersion", I32(VERSION))
    h.add("EncryptionType", I32(0))
    ts = h.add("CreationTimeStamp")
    for k, v in (("Version", 1000), ("Year", 1970), ("Month", 1), ("Day", 1), ("Hour", 10),
                 ("Minute", 0), ("Second", 0), ("Millisecond", 0)):
        ts.add(k, I32(v))
    h.add("Creator", creator)
    roots += [h, Node("FileId", Raw(_FILE_ID)), Node("CreationTime", _TIME_ID), Node("Creator", creator)]
    g = Node("GlobalSettings")
    g.add("Version", I32(1000))
    _p70(g, [("UpAxis", "int", "Integer", "", I32(2)), ("UpAxisSign", "int", "Integer", "", I32(1)),
             ("FrontAxis", "int", "Integer", "", I32(1)), ("FrontAxisSign", "int", "Integer", "", I32(-1)),
             ("CoordAxis", "int", "Integer", "", I32(0)), ("CoordAxisSign", "int", "Integer", "", I32(1)),
             ("OriginalUpAxis", "int", "Integer", "", I32(2)), ("OriginalUpAxisSign", "int", "Integer", "", I32(1)),
             ("UnitScaleFactor", "double", "Number", "", 1.0),
             ("OriginalUnitScaleFactor", "double", "Number", "", 1.0),
             ("AmbientColor", "ColorRGB", "Color", "", 0.0, 0.0, 0.0),
             ("DefaultCamera", "KString", "", "", "Producer Perspective"),
             ("TimeMode", "enum", "", "", I32(11)),
             ("TimeSpanStart", "KTime", "Time", "", I64(0)),
             ("TimeSpanStop", "KTime", "Time", "", I64(46186158000)),
             ("CustomFrameRate", "double", "Number", "", 30.0)])
    roots.append(g)


def _texture(objects, ids, t, fbx_dir, conns, count):
    import os
    fn = os.path.abspath(t["file"])
    rel = os.path.relpath(fn, fbx_dir) if fbx_dir else os.path.basename(fn)
    nm = t["path"].split(".")[-1]
    vid = ids()
    v = objects.add("Video", vid, _name(nm, "Video"), "Clip")
    v.add("Type", "Clip")
    _p70(v, [("Path", "KString", "XRefUrl", "", fn), ("RelPath", "KString", "XRefUrl", "", rel)])
    v.add("UseMipMap", I32(0))
    v.add("Filename", fn)
    v.add("RelativeFilename", rel)
    tid = ids()
    tx = objects.add("Texture", tid, _name(nm, "Texture"), "")
    tx.add("Type", "TextureVideoClip")
    tx.add("Version", I32(202))
    tx.add("TextureName", _name(nm, "Texture"))
    _p70(tx, [("UVSet", "KString", "", "", "UVChannel_1"), ("UseMaterial", "bool", "", "", I32(1))])
    tx.add("Media", _name(nm, "Video"))
    tx.add("FileName", fn)
    tx.add("RelativeFilename", rel)
    tx.add("ModelUVTranslation", 0.0, 0.0)
    tx.add("ModelUVScaling", 1.0, 1.0)
    tx.add("Texture_Alpha_Source", "None")
    tx.add("Cropping", I32(0), I32(0), I32(0), I32(0))
    conns.append(("OO", vid, tid))
    count("Texture")
    count("Video")
    return tid


def build_scene(mesh, lod_index=0, creator="LiS Uncook", fbx_dir=None):
    """Return FBX root nodes for one LOD of a Mesh (skeletal or static) or a bare skeleton."""
    ids = _Ids()
    roots = []
    _header(roots, creator)
    objects = Node("Objects")
    conns = []
    counts = {}

    def count(t, n=1):
        counts[t] = counts.get(t, 0) + n

    lod = mesh.lods[lod_index] if mesh.lods else None
    mesh_model = None
    geom_id = None
    if lod is not None:
        nv = len(lod.positions)
        geom_id = ids()
        g = objects.add("Geometry", geom_id, _name(mesh.name, "Geometry"), "Mesh")
        g.add("Properties70")
        g.add("GeometryVersion", I32(124))
        g.add("Vertices", darr(_to_fbx_vec(lod.positions)))
        tri = lod.indices.reshape(-1, 3).astype(np.int64)
        # keep only triangles that belong to a section
        keep = np.zeros(len(tri), bool)
        tri_mat = np.zeros(len(tri), np.int32)
        for s in lod.sections:
            a = s["first"] // 3
            keep[a:a + s["tris"]] = True
            tri_mat[a:a + s["tris"]] = s["mat"]
        tri, tri_mat = tri[keep], tri_mat[keep]
        pvi = tri.copy()
        pvi[:, 2] = -pvi[:, 2] - 1
        g.add("PolygonVertexIndex", iarr(pvi))

        def layer_el(kind, data_name, data, extra=()):
            le = g.add(kind, I32(0))
            le.add("Version", I32(101))
            le.add("Name", "")
            le.add("MappingInformationType", "ByVertice")
            le.add("ReferenceInformationType", "Direct")
            le.add(data_name, darr(data))
            for e in extra:
                le.add(*e)
            return le

        n = _to_fbx_vec(lod.normals)
        layer_el("LayerElementNormal", "Normals", n)
        t = lod.tangents[:, :3].astype(np.float64)
        b = np.cross(lod.normals.astype(np.float64), t) * lod.tangents[:, 3:4]
        layer_el("LayerElementBinormal", "Binormals", _to_fbx_vec(b))
        layer_el("LayerElementTangent", "Tangents", _to_fbx_vec(t))
        uv_layers = []
        for ui, uv in enumerate(lod.uvs):
            le = g.add("LayerElementUV", I32(ui))
            le.add("Version", I32(101))
            le.add("Name", "UVChannel_%d" % (ui + 1))
            le.add("MappingInformationType", "ByVertice")
            le.add("ReferenceInformationType", "Direct")
            u = uv.astype(np.float64).copy()
            u[:, 1] = 1.0 - u[:, 1]
            le.add("UV", darr(u))
            uv_layers.append(ui)
        if lod.colors is not None:
            le = g.add("LayerElementColor", I32(0))
            le.add("Version", I32(101))
            le.add("Name", "Col")
            le.add("MappingInformationType", "ByVertice")
            le.add("ReferenceInformationType", "Direct")
            le.add("Colors", darr(lod.colors.astype(np.float64) / 255.0))
        le = g.add("LayerElementSmoothing", I32(0))
        le.add("Version", I32(102))
        le.add("Name", "")
        le.add("MappingInformationType", "ByPolygon")
        le.add("ReferenceInformationType", "Direct")
        le.add("Smoothing", iarr(np.ones(len(tri), np.int32)))
        le = g.add("LayerElementMaterial", I32(0))
        le.add("Version", I32(101))
        le.add("Name", "")
        le.add("MappingInformationType", "ByPolygon")
        le.add("ReferenceInformationType", "IndexToDirect")
        le.add("Materials", iarr(tri_mat))
        for li in range(max(1, len(uv_layers))):
            lay = g.add("Layer", I32(li))
            lay.add("Version", I32(100))
            types = [("LayerElementUV", li)] if li < len(uv_layers) else []
            if li == 0:
                types = [("LayerElementNormal", 0), ("LayerElementBinormal", 0), ("LayerElementTangent", 0),
                         ("LayerElementSmoothing", 0), ("LayerElementMaterial", 0)] + types
                if lod.colors is not None:
                    types.append(("LayerElementColor", 0))
            for tname, ti in types:
                e = lay.add("LayerElement")
                e.add("Type", tname)
                e.add("TypedIndex", I32(ti))
        count("Geometry")

        mesh_model = ids()
        mm = objects.add("Model", mesh_model, _name(mesh.name, "Model"), "Mesh")
        mm.add("Version", I32(232))
        _p70(mm, [("DefaultAttributeIndex", "int", "Integer", "", I32(0)),
                  ("InheritType", "enum", "", "", I32(1))])
        mm.add("Shading", True)
        mm.add("Culling", "CullingOff")
        count("Model")
        conns.append(("OO", geom_id, mesh_model))
        conns.append(("OO", mesh_model, I64(0)))
        slot_tex = getattr(mesh, "slot_textures", None) or []
        tex_done = {}
        for si, (slot, path) in enumerate(mesh.materials):
            mid = ids()
            mat = objects.add("Material", mid, _name(slot, "Material"), "")
            mat.add("Version", I32(102))
            mat.add("ShadingModel", "phong")
            mat.add("MultiLayer", I32(0))
            _p70(mat, [("DiffuseColor", "Color", "", "A", 0.8, 0.8, 0.8)])
            conns.append(("OO", mid, mesh_model))
            count("Material")
            for kind, prop in (("basecolor", "DiffuseColor"), ("normal", "NormalMap")):
                t = (slot_tex[si] if si < len(slot_tex) else {}).get(kind)
                if not t or not t.get("file"):
                    continue
                tid = tex_done.get(t["file"])
                if tid is None:
                    tid = tex_done[t["file"]] = _texture(objects, ids, t, fbx_dir, conns, count)
                conns.append(("OP", tid, mid, prop))

    # ---- skeleton
    bone_ids = []
    G_fbx = []
    if mesh.bones:
        G = global_matrices(mesh.bones)
        G_fbx = [_S @ M @ _S for M in G]
        for i, bone in enumerate(mesh.bones):
            name, parent = bone[0], bone[1]
            L = np.linalg.inv(G_fbx[parent]) @ G_fbx[i] if parent >= 0 else G_fbx[i]
            t, r, s = _decompose(L)
            aid = ids()
            na = objects.add("NodeAttribute", aid, _name(name, "NodeAttribute"), "LimbNode")
            _p70(na, [("Size", "double", "Number", "", 1.0)])
            na.add("TypeFlags", "Skeleton")
            bid = ids()
            bm = objects.add("Model", bid, _name(name, "Model"), "LimbNode")
            bm.add("Version", I32(232))
            _p70(bm, [("InheritType", "enum", "", "", I32(1)),
                      ("DefaultAttributeIndex", "int", "Integer", "", I32(0)),
                      ("Lcl Translation", "Lcl Translation", "", "A", *map(float, t)),
                      ("Lcl Rotation", "Lcl Rotation", "", "A", *map(float, r)),
                      ("Lcl Scaling", "Lcl Scaling", "", "A", *map(float, s))])
            bm.add("Shading", True)
            bm.add("Culling", "CullingOff")
            bone_ids.append(bid)
            conns.append(("OO", aid, bid))
            count("NodeAttribute")
            count("Model")
        for i, bone in enumerate(mesh.bones):
            conns.append(("OO", bone_ids[i], bone_ids[bone[1]] if bone[1] >= 0 else I64(0)))

    # ---- skin
    if lod is not None and mesh.bones and lod.bone_idx is not None:
        skin = ids()
        sk = objects.add("Deformer", skin, _name(mesh.name, "Deformer"), "Skin")
        sk.add("Version", I32(101))
        sk.add("Link_DeformAcuracy", 50.0)
        count("Deformer")
        conns.append(("OO", skin, geom_id))
        bi = lod.bone_idx.ravel()
        bw = lod.bone_w.ravel()
        vi = np.repeat(np.arange(len(lod.positions)), lod.bone_idx.shape[1])
        m = bw > 0
        bi, bw, vi = bi[m], bw[m], vi[m]
        # normalise per vertex (8-bit weights)
        tot = np.bincount(vi, weights=bw, minlength=len(lod.positions))
        bw = bw / np.where(tot[vi] > 0, tot[vi], 1.0)
        order = np.lexsort((vi, bi))
        bi, bw, vi = bi[order], bw[order], vi[order]
        splits = np.searchsorted(bi, np.arange(len(mesh.bones) + 1))
        for b in range(len(mesh.bones)):
            a, z = splits[b], splits[b + 1]
            cid = ids()
            cl = objects.add("Deformer", cid, _name(mesh.bones[b][0], "SubDeformer"), "Cluster")
            cl.add("Version", I32(100))
            cl.add("UserData", "", "")
            cl.add("Indexes", iarr(vi[a:z]))
            cl.add("Weights", darr(bw[a:z]))
            cl.add("Transform", _mat16(np.linalg.inv(G_fbx[b])))
            cl.add("TransformLink", _mat16(G_fbx[b]))
            conns.append(("OO", cid, skin))
            conns.append(("OO", bone_ids[b], cid))
            count("Deformer")
        pid = ids()
        pose = objects.add("Pose", pid, _name("BindPose", "Pose"), "BindPose")
        pose.add("Type", "BindPose")
        pose.add("Version", I32(100))
        pose.add("NbPoseNodes", I32(len(mesh.bones) + 1))
        pn = pose.add("PoseNode")
        pn.add("Node", mesh_model)
        pn.add("Matrix", _mat16(np.eye(4)))
        for b in range(len(mesh.bones)):
            pn = pose.add("PoseNode")
            pn.add("Node", bone_ids[b])
            pn.add("Matrix", _mat16(G_fbx[b]))
        count("Pose")

    # ---- morph targets
    if lod is not None and mesh.morphs:
        bs = ids()
        b = objects.add("Deformer", bs, _name(mesh.name, "Deformer"), "BlendShape")
        b.add("Version", I32(100))
        count("Deformer")
        conns.append(("OO", bs, geom_id))
        for name, lods in mesh.morphs:
            if lod_index not in lods:
                continue
            idx, dpos, dnrm = lods[lod_index]
            ok = idx < len(lod.positions)
            idx, dpos = idx[ok], dpos[ok]
            o = np.argsort(idx, kind="stable")
            idx, dpos = idx[o], dpos[o]
            ch = ids()
            c = objects.add("Deformer", ch, _name(name, "SubDeformer"), "BlendShapeChannel")
            c.add("Version", I32(100))
            c.add("DeformPercent", 0.0)
            c.add("FullWeights", darr([100.0]))
            sh = ids()
            s = objects.add("Geometry", sh, _name(name, "Geometry"), "Shape")
            s.add("Version", I32(100))
            s.add("Indexes", iarr(idx))
            s.add("Vertices", darr(_to_fbx_vec(dpos)))
            conns.append(("OO", sh, ch))
            conns.append(("OO", ch, bs))
            count("Deformer")
            count("Geometry")

    # ---- static mesh sockets (UE imports SOCKET_* nulls)
    if mesh.kind == "static" and mesh_model is not None:
        for so in mesh.sockets:
            loc = so.get("Location") or {}
            rot = so.get("Rotation") or {}
            scl = so.get("Scale") or {}
            nid = ids()
            na = objects.add("NodeAttribute", nid, _name("SOCKET_" + so["Name"], "NodeAttribute"), "Null")
            na.add("TypeFlags", "Null")
            sid = ids()
            sm = objects.add("Model", sid, _name("SOCKET_" + so["Name"], "Model"), "Null")
            sm.add("Version", I32(232))
            _p70(sm, [("Lcl Translation", "Lcl Translation", "", "A",
                       float(loc.get("X", 0)), -float(loc.get("Y", 0)), float(loc.get("Z", 0))),
                      ("Lcl Rotation", "Lcl Rotation", "", "A",
                       float(rot.get("Roll", 0)), -float(rot.get("Pitch", 0)), -float(rot.get("Yaw", 0))),
                      ("Lcl Scaling", "Lcl Scaling", "", "A",
                       float(scl.get("X", 1)), float(scl.get("Y", 1)), float(scl.get("Z", 1)))])
            conns.append(("OO", nid, sid))
            conns.append(("OO", sid, mesh_model))
            count("NodeAttribute")
            count("Model")

    # ---- documents / definitions / connections
    d = Node("Documents")
    d.add("Count", I32(1))
    doc = d.add("Document", I64(999999), "Scene", "Scene")
    _p70(doc, [("SourceObject", "object", "", ""), ("ActiveAnimStackName", "KString", "", "", "")])
    doc.add("RootNode", I64(0))
    roots += [d, Node("References")]
    defs = Node("Definitions")
    defs.add("Version", I32(100))
    defs.add("Count", I32(sum(counts.values()) + 1))
    defs.add("ObjectType", "GlobalSettings").add("Count", I32(1))
    for t, n in counts.items():
        defs.add("ObjectType", t).add("Count", I32(n))
    roots.append(defs)
    roots.append(objects)
    c = Node("Connections")
    for cn in conns:
        c.add("C", *cn)
    roots.append(c)
    takes = Node("Takes")
    takes.add("Current", "")
    roots.append(takes)
    return roots


def write_mesh(path, mesh, lod_index=0):
    import os
    return write(path, build_scene(mesh, lod_index, fbx_dir=os.path.dirname(os.path.abspath(path))))


# ---------------------------------------------------------------------------
def load_mesh(path):
    """Minimal FBX -> arrays loader used by the self-test (positions in Unreal space)."""
    ver, roots = read(path)
    objs = find(roots, "Objects")[0]
    out = {"version": ver, "geometries": {}, "models": {}, "deformers": {}, "conns": []}
    for o in objs.children:
        oid = o.props[0]
        name = o.props[1].split(b"\x00\x01")[0].decode("utf-8") if isinstance(o.props[1], bytes) else o.props[1].split("\x00\x01")[0]
        rec = {"name": name, "type": o.props[2], "node": o}
        {"Geometry": out["geometries"], "Model": out["models"], "Deformer": out["deformers"]}.get(o.name, {})[oid] = rec
    for c in find(roots, "Connections")[0].children:
        out["conns"].append(tuple(c.props[1:3]))
    return out
