"""Find the normal map and base colour texture behind each material slot of a mesh.

Material instances: TextureParameterValues, then the parent chain. Base materials: the textures in
TextureStreamingData, resolved to full paths through AssetRegistry.bin. Results point at the PNGs the
texture exporter writes (<output>/<game path>.png), so the FBX/GLB previews show the game's textures.
"""
import os
import re

from .package import Package
from .properties import read_properties

_CACHE = {}

NORMAL_NAME = re.compile(r"normal|(^|_)n(rm|m)?$|_nrm|_norm", re.I)
NORMAL_PARAM_BAD = re.compile(r"detail|wrinkle|wm\d|blend|micro|flake", re.I)
COLOR_NAME = re.compile(r"base ?colou?r|diffuse|albedo|(^|_)(bc|d|c|diff|col|color)$|^colou?r( map)?$", re.I)
DEFAULTS = re.compile(r"^(TX_|T_Default|DefaultTexture|Default)", re.I)


def _obj(ref):
    if not isinstance(ref, str):
        return None
    m = re.match(r"^\w+'(.*)'$", ref)
    return m.group(1) if m else (ref if ref.startswith("/") else None)


def _pkg_file(content_root, game_path):
    if not content_root or not game_path or not game_path.startswith("/Game/"):
        return None
    f = os.path.join(content_root, *game_path[len("/Game/"):].split(".")[0].split("/")) + ".uasset"
    return f if os.path.isfile(f) else None


def _registry_info(path):
    try:
        from .assetregistry import current_index
    except ImportError:
        return None
    idx = current_index()
    if not idx:
        return None
    name = path.split(".")[-1].split("/")[-1].lower()
    for e in idx.get("textures", {}).get(name, []):
        if e[0].split(".")[0] == path.split(".")[0]:
            return {"path": e[0], "class": e[1], "srgb": str(e[2]).lower() == "true", "compression": e[3]}
    return None


def material_textures(mat_path, content_root, depth=0):
    """{parameter or texture name: texture object path} for a material / instance (parents merged)."""
    key = (mat_path, content_root)
    if key in _CACHE:
        return _CACHE[key]
    out = {}
    _CACHE[key] = out
    f = _pkg_file(content_root, mat_path)
    if f is None or depth > 8:
        return out
    try:
        pkg = Package(f)
        exp = next(e for e in pkg.exports if e.outer == 0 and pkg.class_name(e).startswith("Material"))
        r, _ = pkg.export_reader(exp)
        props = read_properties(r)
    except Exception:
        return out
    parent = _obj(props.get("Parent"))
    if parent:
        out.update(material_textures(parent.split(".")[0], content_root, depth + 1))
    for tp in props.get("TextureParameterValues") or []:
        name = (tp.get("ParameterInfo") or {}).get("Name") or tp.get("ParameterName")
        p = _obj(tp.get("ParameterValue"))
        if name and p:
            out[str(name)] = p
    if not props.get("TextureParameterValues"):
        try:
            from .assetregistry import index_find_texture
        except ImportError:
            index_find_texture = None
        for sd in props.get("TextureStreamingData") or []:
            n = sd.get("TextureName")
            if n and index_find_texture and str(n) not in out:
                info = index_find_texture(str(n), near=mat_path)
                if info:
                    out[str(n)] = info["path"]
    return out


def classify(textures):
    """Pick {'normal': path, 'basecolor': path} from a {name: path} map."""
    best = {}
    for name, path in textures.items():
        tex = path.split(".")[-1]
        info = _registry_info(path)
        comp = (info or {}).get("compression", "")
        is_default = bool(DEFAULTS.match(tex))
        score_n = 0
        if "Normalmap" in comp:
            score_n += 3
        if NORMAL_NAME.search(name) or NORMAL_NAME.search(tex):
            score_n += 2
        if NORMAL_PARAM_BAD.search(name):
            score_n -= 2
        if score_n > 0:
            score_n += 0 if is_default else 1
            if score_n > best.get("normal", (0, None))[0]:
                best["normal"] = (score_n, path)
            continue
        score_c = 0
        if COLOR_NAME.search(name) or COLOR_NAME.search(tex):
            score_c += 2
        if info and info.get("srgb") and comp in ("TC_Default", ""):
            score_c += 1
        if score_c >= 2:
            score_c += 0 if is_default else 1
            if score_c > best.get("basecolor", (0, None))[0]:
                best["basecolor"] = (score_c, path)
    return {k: v[1] for k, v in best.items()}


def texture_file(tex_path, out_root, opengl_normal=False):
    """Where the texture exporter writes the PNG for a /Game texture path (_GL.png: OpenGL-style normal map)."""
    rel = tex_path.split(".")[0][len("/Game/"):] if tex_path.startswith("/Game/") else None
    if not rel or not out_root:
        return None
    return os.path.join(out_root, *rel.split("/")) + ("_GL.png" if opengl_normal else ".png")


def slot_textures(mesh, content_root, out_root):
    """For each material slot: {'normal': {'path':..., 'file':...}, 'basecolor': {...}}."""
    res = []
    for slot, ref in mesh.materials:
        p = _obj(ref) if isinstance(ref, str) else None
        picked = classify(material_textures(p.split(".")[0], content_root)) if p else {}
        res.append({k: {"path": v, "file": texture_file(v, out_root, k == "normal")} for k, v in picked.items()})
    return res
