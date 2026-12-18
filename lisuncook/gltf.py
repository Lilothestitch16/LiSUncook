"""glTF 2.0 binary (.glb) writer for quick viewing (Blender, Windows 3D Viewer, web viewers).

Unreal (cm, Z-up, left-handed) -> glTF (m, Y-up, right-handed): (x, y, z) -> (x, z, y) * 0.01.
Skinning (up to 8 influences) and morph targets (sparse) are included.
"""
import json
import struct

import numpy as np

from .mesh import global_matrices

_C = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
_A = np.eye(4)
_A[:3, :3] = _C * 0.01
_A_INV = np.linalg.inv(_A)


def _v(a):
    return (np.asarray(a, dtype=np.float64) @ _C.T)


def _quat(R):
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s, 0.25 / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    return list(map(float, q / np.linalg.norm(q)))


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, arr, target=None):
        while len(self.data) % 4:
            self.data += b"\x00"
        b = np.ascontiguousarray(arr).tobytes()
        v = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(b)}
        if target:
            v["target"] = target
        self.data += b
        self.views.append(v)
        return len(self.views) - 1

    def acc(self, arr, ctype, typ, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        a = {"bufferView": self.view(arr, target), "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = [float(x) for x in arr.min(0)]
            a["max"] = [float(x) for x in arr.max(0)]
        self.accessors.append(a)
        return len(self.accessors) - 1

    def sparse_vec3(self, count, idx, vals):
        idx = np.ascontiguousarray(idx, dtype=np.uint32)
        vals = np.ascontiguousarray(vals, dtype=np.float32)
        a = {"componentType": 5126, "count": int(count), "type": "VEC3",
             "min": [float(x) for x in np.minimum(vals.min(0), 0)] if len(vals) else [0.0, 0.0, 0.0],
             "max": [float(x) for x in np.maximum(vals.max(0), 0)] if len(vals) else [0.0, 0.0, 0.0]}
        if len(idx):
            a["sparse"] = {"count": int(len(idx)),
                           "indices": {"bufferView": self.view(idx), "componentType": 5125},
                           "values": {"bufferView": self.view(vals)}}
        self.accessors.append(a)
        return len(self.accessors) - 1


def build(mesh, lod_index=0, base_dir=None):
    buf = _Buf()
    nodes, meshes, materials, skins = [], [], [], []
    images, textures = [], []
    img_index = {}

    def _tex_index(fn):
        import os
        from urllib.parse import quote
        if fn not in img_index:
            rel = os.path.relpath(os.path.abspath(fn), base_dir) if base_dir else os.path.basename(fn)
            images.append({"uri": quote(rel.replace(os.sep, "/"))})
            textures.append({"source": len(images) - 1, "sampler": 0})
            img_index[fn] = len(textures) - 1
        return img_index[fn]
    scene_nodes = []
    lod = mesh.lods[lod_index] if mesh.lods else None
    joint_nodes = []
    if mesh.bones:
        G = [_A @ M @ _A_INV for M in global_matrices(mesh.bones)]
        base = len(nodes)
        for i, b in enumerate(mesh.bones):
            L = np.linalg.inv(G[b[1]]) @ G[i] if b[1] >= 0 else G[i]
            s = np.linalg.norm(L[:3, :3], axis=0)
            R = L[:3, :3] / np.where(s == 0, 1, s)[None, :]
            if np.linalg.det(R) < 0:
                s[0] = -s[0]
                R[:, 0] = -R[:, 0]
            nodes.append({"name": b[0], "translation": list(map(float, L[:3, 3])),
                          "rotation": _quat(R), "scale": list(map(float, s))})
            joint_nodes.append(base + i)
        for i, b in enumerate(mesh.bones):
            if b[1] >= 0:
                nodes[base + b[1]].setdefault("children", []).append(base + i)
            else:
                scene_nodes.append(base + i)
        ibm = np.stack([np.linalg.inv(M).T.astype(np.float32) for M in G])
        skins.append({"joints": joint_nodes, "inverseBindMatrices": buf.acc(ibm.reshape(-1, 16), 5126, "MAT4"),
                      "skeleton": scene_nodes[0] if scene_nodes else joint_nodes[0]})
    if lod is not None:
        P = (_v(lod.positions) * 0.01).astype(np.float32)
        N = _v(lod.normals)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)
        T = _v(lod.tangents[:, :3])
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)
        W = -np.sign(lod.tangents[:, 3:4])
        W[W == 0] = 1
        attrs = {"POSITION": buf.acc(P, 5126, "VEC3", 34962, minmax=True),
                 "NORMAL": buf.acc(N.astype(np.float32), 5126, "VEC3", 34962),
                 "TANGENT": buf.acc(np.concatenate([T, W], 1).astype(np.float32), 5126, "VEC4", 34962)}
        for ui, uv in enumerate(lod.uvs):
            attrs["TEXCOORD_%d" % ui] = buf.acc(uv.astype(np.float32), 5126, "VEC2", 34962)
        if lod.colors is not None:
            attrs["COLOR_0"] = buf.acc(lod.colors.astype(np.uint8), 5121, "VEC4", 34962, normalized=True)
        if mesh.bones and lod.bone_idx is not None:
            k = lod.bone_idx.shape[1]
            w = lod.bone_w.astype(np.float32)
            w = w / np.maximum(w.sum(1, keepdims=True), 1e-8)
            for s in range(0, k, 4):
                ji = lod.bone_idx[:, s:s + 4]
                ww = w[:, s:s + 4]
                if ji.shape[1] < 4:
                    ji = np.pad(ji, ((0, 0), (0, 4 - ji.shape[1])))
                    ww = np.pad(ww, ((0, 0), (0, 4 - ww.shape[1])))
                ji = np.where(ww > 0, ji, 0)
                attrs["JOINTS_%d" % (s // 4)] = buf.acc(ji.astype(np.uint16), 5123, "VEC4", 34962)
                attrs["WEIGHTS_%d" % (s // 4)] = buf.acc(ww.astype(np.float32), 5126, "VEC4", 34962)
        targets, names = [], []
        for name, lods in mesh.morphs:
            if lod_index not in lods:
                continue
            idx, dpos, _ = lods[lod_index]
            ok = idx < len(P)
            idx, dpos = idx[ok], dpos[ok]
            o = np.argsort(idx, kind="stable")
            targets.append({"POSITION": buf.sparse_vec3(len(P), idx[o], _v(dpos[o]) * 0.01)})
            names.append(name)
        slot_tex = getattr(mesh, "slot_textures", None) or []
        for si, (slot, path) in enumerate(mesh.materials):
            mat = {"name": slot, "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.8, 0.8, 1.0],
                                                           "metallicFactor": 0.0, "roughnessFactor": 0.6}}
            st = slot_tex[si] if si < len(slot_tex) else {}
            if st.get("basecolor", {}).get("file"):
                mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": _tex_index(st["basecolor"]["file"])}
                mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
            if st.get("normal", {}).get("file"):
                mat["normalTexture"] = {"index": _tex_index(st["normal"]["file"])}
            materials.append(mat)
        prims = []
        for s in lod.sections:
            ind = lod.indices[s["first"]:s["first"] + 3 * s["tris"]].astype(np.uint32)
            if not len(ind):
                continue
            p = {"attributes": attrs, "indices": buf.acc(ind, 5125, "SCALAR", 34963), "mode": 4}
            if s["mat"] < len(materials):
                p["material"] = s["mat"]
            if targets:
                p["targets"] = targets
            prims.append(p)
        m = {"name": mesh.name, "primitives": prims}
        if names:
            m["extras"] = {"targetNames": names}
            m["weights"] = [0.0] * len(names)
        meshes.append(m)
        node = {"name": mesh.name, "mesh": 0}
        if skins:
            node["skin"] = 0
        nodes.append(node)
        scene_nodes.insert(0, len(nodes) - 1)
    doc = {"asset": {"version": "2.0", "generator": "LiS Uncook"}, "scene": 0,
           "scenes": [{"nodes": scene_nodes}], "nodes": nodes,
           "buffers": [{"byteLength": len(buf.data)}], "bufferViews": buf.views, "accessors": buf.accessors}
    if meshes:
        doc["meshes"] = meshes
    if materials:
        doc["materials"] = materials
    if skins:
        doc["skins"] = skins
    if images:
        doc["images"] = images
        doc["textures"] = textures
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    return doc, bytes(buf.data)


def write(path, mesh, lod_index=0):
    import os
    doc, bin_ = build(mesh, lod_index, os.path.dirname(os.path.abspath(path)))
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    bin_ += b"\x00" * (-len(bin_) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(bin_), 0x004E4942) + bin_
    with open(path, "wb") as f:
        f.write(out)
    return len(out)
