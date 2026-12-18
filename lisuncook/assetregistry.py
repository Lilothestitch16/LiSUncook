"""Cooked AssetRegistry.bin reader (UE 4.2x, FAssetRegistryVersion 6).

Gives every asset's object path, class and tags, plus the package dependency
graph, so the uncooker can resolve full texture paths, parents and load order.
"""
import struct
from collections import defaultdict

from .archive import Reader, ParseError


class AssetData:
    __slots__ = ("object_path", "package_path", "asset_class", "package_name", "asset_name", "tags", "chunks", "flags")

    def __repr__(self):
        return "<%s %s>" % (self.asset_class, self.object_path)


class AssetRegistry:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        self.assets = []
        self.by_object = {}
        self.by_package = defaultdict(list)
        self.by_name = defaultdict(list)
        self.depends = defaultdict(set)      # package -> packages it depends on (hard + soft)
        self.hard_depends = defaultdict(set)
        self.referencers = defaultdict(set)
        self.dependency_error = None
        self._parse()

    # ------------------------------------------------------------------
    def _parse(self):
        d = self.data
        r = Reader(d, 0)
        self.guid = r.guid()
        self.version = r.i32()
        name_off = r.i64()
        if not (0 < name_off < len(d)):
            raise ParseError("unsupported asset registry layout")
        nr = Reader(d, name_off)
        n = nr.i32()
        names = []
        for _ in range(n):
            names.append(nr.fstring())
            nr.u32()
        self.names = names
        r.names = names
        count = r.i32()
        for _ in range(count):
            a = AssetData()
            a.object_path = r.fname()
            a.package_path = r.fname()
            a.asset_class = r.fname()
            a.package_name = r.fname()
            a.asset_name = r.fname()
            tags = {}
            for _ in range(r.i32()):
                k = r.fname()
                tags[k] = r.fstring()
            a.tags = tags
            a.chunks = r.array(r.i32)
            a.flags = r.u32()
            self.assets.append(a)
            self.by_object[a.object_path] = a
            self.by_package[a.package_name].append(a)
            self.by_name[a.asset_name.lower()].append(a)
        self._end_assets = r.pos
        try:
            self._parse_dependencies(r)
        except Exception as e:  # dependency layout differs between versions; assets are still usable
            self.dependency_error = str(e)

    def _identifier(self, r):
        bits = r.u8()
        pkg = obj = typ = val = None
        if bits & 1:
            pkg = r.fname()
        if bits & 2:
            typ = r.fname()
        if bits & 4:
            obj = r.fname()
        if bits & 8:
            val = r.fname()
        return pkg, typ, obj, val

    def _parse_dependencies(self, r):
        nodes = r.i32()
        if not 0 <= nodes <= 10000000:
            raise ParseError("bad dependency node count %d" % nodes)
        idents = []
        raw = []
        for _ in range(nodes):
            ident = self._identifier(r)
            nh, ns, nsn, nsm, nhm = (r.i32() for _ in range(5))
            for v in (nh, ns, nsn, nsm, nhm):
                if not 0 <= v <= nodes:
                    raise ParseError("bad dependency count")
            hard = [r.i32() for _ in range(nh)]
            soft = [r.i32() for _ in range(ns)]
            [r.i32() for _ in range(nsn + nsm + nhm)]
            idents.append(ident)
            raw.append((hard, soft))
        for i, (hard, soft) in enumerate(raw):
            pkg = idents[i][0]
            if pkg is None or idents[i][3] is not None:
                continue
            for j in hard + soft:
                if 0 <= j < nodes and idents[j][0] and idents[j][3] is None:
                    dep = idents[j][0]
                    self.depends[pkg].add(dep)
                    if j in hard:
                        self.hard_depends[pkg].add(dep)
                    self.referencers[dep].add(pkg)

    # ------------------------------------------------------------------ queries
    def asset(self, object_or_package_path):
        p = object_or_package_path
        if p in self.by_object:
            return self.by_object[p]
        lst = self.by_package.get(p.split(".")[0])
        return lst[0] if lst else None

    def classes(self):
        c = defaultdict(int)
        for a in self.assets:
            c[a.asset_class] += 1
        return dict(c)

    def textures_used_by(self, package):
        """Texture assets the package depends on (directly)."""
        out = []
        for dep in sorted(self.depends.get(package, ())):
            for a in self.by_package.get(dep, ()):
                if a.asset_class.startswith("Texture"):
                    out.append(a)
        return out

    def find_texture(self, name, near=None):
        """Resolve a bare texture name (e.g. from TextureStreamingData) to an asset; prefer `near` folders."""
        cands = [a for a in self.by_name.get(name.lower(), ()) if a.asset_class.startswith("Texture")]
        if not cands:
            return None
        if near:
            cands.sort(key=lambda a: -_common_prefix(a.package_path, near))
        return cands[0]

    def is_normal_map(self, a):
        t = a.tags
        for k in ("CompressionSettings", "Format"):
            v = t.get(k, "")
            if "Normal" in v or v in ("TC_Normalmap", "PF_BC5"):
                return True
        return False

    def is_srgb(self, a):
        v = a.tags.get("SRGB")
        if v is None:
            return None
        return v.lower() in ("true", "1")


def _common_prefix(a, b):
    n = 0
    for x, y in zip(a.split("/"), b.split("/")):
        if x != y:
            break
        n += 1
    return n


# ---------------------------------------------------------------------------
# Compact index shared with worker processes
_INDEX = None


def build_index(reg):
    tex = {}
    mats = {}
    for a in reg.assets:
        c = a.asset_class
        if c.startswith("Texture"):
            tex.setdefault(a.asset_name.lower(), []).append(
                [a.object_path, c, a.tags.get("SRGB", ""), a.tags.get("CompressionSettings", ""), a.package_path])
        elif c in ("Material", "MaterialInstanceConstant", "MaterialFunction"):
            mats[a.package_name] = {"class": c, "parent": a.tags.get("Parent"), "shading": a.tags.get("ShadingModel"),
                                    "blend": a.tags.get("BlendMode")}
    return {"textures": tex, "materials": mats}


def write_index(reg, path):
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(build_index(reg), f)


def load_index(path):
    global _INDEX
    import json
    if path and (_INDEX is None or _INDEX.get("_path") != path):
        with open(path, encoding="utf-8") as f:
            _INDEX = json.load(f)
        _INDEX["_path"] = path
    return _INDEX


def current_index():
    return _INDEX


def index_find_texture(name, near=None):
    idx = _INDEX
    if not idx or not name:
        return None
    cands = idx["textures"].get(name.lower())
    if not cands:
        return None
    if near:
        cands = sorted(cands, key=lambda c: -_common_prefix(c[4], near))
    obj, cls, srgb, comp, _ = cands[0]
    return {"path": obj, "class": cls, "srgb": srgb.lower() == "true", "compression": comp}


def sampler_for(srgb, compression):
    """UE4 sampler type a texture with these settings must be sampled with."""
    c = compression or ""
    if c == "TC_Normalmap":
        return "SAMPLERTYPE_Normal"
    if c == "TC_Grayscale":
        return "SAMPLERTYPE_Grayscale" if srgb else "SAMPLERTYPE_LinearGrayscale"
    if c == "TC_Alpha":
        return "SAMPLERTYPE_Alpha"
    if c == "TC_Masks":
        return "SAMPLERTYPE_Masks"
    if c == "TC_DistanceFieldFont":
        return "SAMPLERTYPE_DistanceFieldFont"
    return "SAMPLERTYPE_Color" if srgb else "SAMPLERTYPE_LinearColor"
