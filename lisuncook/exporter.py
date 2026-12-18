"""Uncook driver: walks a Content folder and writes everything out."""
import hashlib
import json
import os
import re
import struct
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from .archive import ParseError
from .package import Package
from .properties import read_properties
from .material import DecompiledMaterial
from . import dxbc as dx
from . import ueshader
from . import rebuild

# class names handled by the texture / mesh exporters (their modules need numpy, so they are imported lazily)
TEXTURE_CLASSES = {"Texture2D", "TextureCube", "LightMapTexture2D", "ShadowMapTexture2D",
                   "LightMapVirtualTexture2D", "VolumeTexture", "Texture2DDynamic", "TextureLightProfile",
                   "VirtualTexture2D"}
MESH_CLASSES = {"SkeletalMesh", "StaticMesh", "Skeleton", "DestructibleMesh"}
FOLIAGE_CLASSES = {"FoliageType_InstancedStaticMesh"}

MATERIAL_CLASSES = {"Material", "MaterialInstanceConstant", "MaterialInstanceDynamic"}
PACKAGE_EXTS = (".uasset", ".umap")


class Options:
    def __init__(self, shaders=True, asm=True, hlsl=True, raw=True, scripts=True, json=True,
                 jobs=None, overwrite=True, registry=None, textures=True, meshes=True, glb=True,
                 content_root=None, incremental=True, minimal=False):
        self.shaders = shaders
        self.asm = asm
        self.hlsl = hlsl
        self.raw = raw
        self.scripts = scripts
        self.json = json
        self.jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
        self.overwrite = overwrite
        self.registry = registry          # path to AssetRegistry.bin (auto-detected when None)
        self.registry_index = None        # compact JSON index written into the output folder
        self.textures = textures          # textures -> .dds + .png/.hdr (+ import script)
        self.meshes = meshes              # skeletal/static meshes + skeletons -> .fbx (+ import script)
        self.glb = glb                    # also write a .glb of every mesh for quick viewing
        self.content_root = content_root  # game Content folder (to look up a mesh's materials/textures)
        self.incremental = incremental    # skip packages unchanged since the last run into the same folder
        # minimal: write only what the Unreal rebuild imports (scripts, .fbx, .png/.hdr) - no previews,
        # reports, JSON dumps, shader files or .dds copies
        self.minimal = minimal
        if minimal:
            self.shaders = self.asm = self.hlsl = self.raw = self.json = self.glb = False
            self.scripts = True
        self.out_root = None


FREQ_SHORT = {"Pixel": "PS", "Vertex": "VS", "Compute": "CS", "Geometry": "GS", "Hull": "HS",
              "Domain": "DS", "DXIL": "DXIL"}


def _fs(sh):
    return FREQ_SHORT.get(sh.frequency, "XX")


def _safe(name):
    s = re.sub(r"[^A-Za-z0-9_.\- ]", "_", name)
    return s[:120] or "_"


_WRITTEN_SCRIPTS = []


def _write(path, data):
    if path.endswith("_rebuild.py") and not path.endswith("_cooked_nodes_rebuild.py"):
        m = re.search(r"^path, name = (u'.*?'), (u'.*?')\s*$", data, re.M) if isinstance(data, str) else None
        if m:
            import ast
            _WRITTEN_SCRIPTS.append(ast.literal_eval(m.group(1)) + "/" + ast.literal_eval(m.group(2)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "wb" if isinstance(data, (bytes, bytearray)) else "w"
    with open(path, mode, **({} if mode == "wb" else {"encoding": "utf-8", "newline": "\n"})) as f:
        f.write(data)


def _jsonable(o):
    if isinstance(o, (bytes, bytearray, memoryview)):
        return bytes(o).hex()
    return str(o)


# --------------------------------------------------------------------------
def dump_package(pkg):
    out = {
        "Package": pkg.package_name,
        "Summary": {
            "LegacyFileVersion": pkg.legacy_version, "FileVersionUE4": pkg.file_version_ue4,
            "PackageFlags": "0x%08X" % pkg.package_flags, "TotalHeaderSize": pkg.total_header_size,
            "NameCount": pkg.name_count, "ImportCount": pkg.import_count,
            "ExportCount": pkg.export_count, "Guid": pkg.guid,
        },
        "Imports": [{"Index": -(i + 1), "ClassPackage": im.class_package, "ClassName": im.class_name,
                     "Outer": pkg.resolve(im.outer, False) if im.outer else None, "ObjectName": im.name}
                    for i, im in enumerate(pkg.imports)],
        "Exports": [],
    }
    for e in pkg.exports:
        ent = {"Index": e.index + 1, "Name": e.name, "Class": pkg.class_name(e),
               "Outer": pkg.resolve(e.outer, False) if e.outer else None,
               "Super": pkg.resolve(e.super_index) if e.super_index else None,
               "Template": pkg.resolve(e.template_index) if e.template_index else None,
               "ObjectFlags": "0x%08X" % e.flags, "SerialSize": e.serial_size,
               "SerialOffset": e.serial_offset}
        try:
            r, end = pkg.export_reader(e)
            ent["Properties"] = read_properties(r)
            ent["NativeDataSize"] = end - r.pos
        except Exception as ex:
            ent["Error"] = "%s: %s" % (type(ex).__name__, ex)
        out["Exports"].append(ent)
    return out


# --------------------------------------------------------------------------
def material_report(m):
    L = []
    P = m.properties
    L.append("%s  (%s)" % (m.pkg.package_name, m.class_name))
    L.append("=" * 78)
    if m.class_name != "Material":
        L.append("Parent: %s" % P.get("Parent"))
    for res in m.resources:
        if res.description:
            L.append("")
            L.append("Shader map: " + res.description)
    L.append("")
    L.append("-- Settings ----------------------------------------------------------------")
    for k, v in P.items():
        if isinstance(v, (bool, int, float, str)) and k not in ("StateId",):
            L.append("  %-40s %s" % (k, v))
    L.append("")
    L.append("-- Material outputs (wiring that survived cooking) -------------------------")
    any_out = False
    for k, v in P.items():
        if isinstance(v, dict) and "ExpressionName" in v:
            any_out = True
            src = v["ExpressionName"]
            const = (" constant=%s" % (v.get("Constant"),)) if v.get("UseConstant") else ""
            L.append("  %-26s <- %s [output %d]%s" % (k, src, v.get("OutputIndex", 0), const))
    if not any_out:
        L.append("  (none: material instance or fully stripped)")
    params = m.parameter_table() if m.class_name == "Material" else []
    if params:
        L.append("")
        L.append("-- Parameters (defaults) ----------------------------------------------------")
        for p in params:
            d = p.get("Default")
            if isinstance(d, dict):
                d = "(" + ", ".join("%s=%.4g" % (k, v) for k, v in d.items() if isinstance(v, (int, float))) + ")"
            L.append("  %-28s %-34s group=%-12s default=%s" % (p["Kind"], '"%s"' % p["Name"], p.get("Group"), d))
    if m.class_name != "Material":
        L.append("")
        L.append("-- Instance overrides ------------------------------------------------------")
        for key in ("ScalarParameterValues", "VectorParameterValues", "TextureParameterValues"):
            for it in P.get(key, []) or []:
                nm = (it.get("ParameterInfo") or {}).get("Name")
                L.append("  %-10s %-34s = %s" % (key.replace("ParameterValues", ""), '"%s"' % nm, it.get("ParameterValue")))
        sp = P.get("StaticParameters") or {}
        if isinstance(sp, dict):
            for it in sp.get("StaticSwitchParameters", []) or []:
                L.append("  %-10s %-34s = %s (override=%s)" % ("Switch", '"%s"' % (it.get("ParameterInfo") or {}).get("Name"), it.get("Value"), it.get("bOverride")))
    es = m.expressions
    if es:
        L.append("")
        L.append("-- Material uniform buffer (cbuffer 'Material' in the shaders) --------------")
        nv = len(es.vectors)
        for i, e in enumerate(es.vectors):
            L.append("  Material[%d]      VectorExpressions[%d] = %s" % (i, i, e.hlsl()))
        for j, e in enumerate(es.scalars):
            L.append("  Material[%d].%s    ScalarExpressions[%d] = %s" % (nv + j // 4, "xyzw"[j % 4], j, e.hlsl()))
        L.append("")
        L.append("-- Material textures / samplers (resource index -> member) -----------------")
        for i, d in enumerate(m.material_resource_members()):
            L.append("  res %-3d %s" % (i, d))
    for ri, res in enumerate(m.resources):
        if not res.shaders:
            continue
        L.append("")
        L.append("-- Shaders (resource %d: %d) ----------------------------------------------" % (ri, len(res.shaders)))
        for k, sh in enumerate(res.shaders):
            L.append("  %3d  %-8s %-36s %s" % (k, sh.frequency, sh.vertex_factory or "(material shader)", sh.type_name))
    return "\n".join(L) + "\n"


def write_shader(sh, base, opts, material=None, extra=None):
    """Write raw/asm/hlsl for one UEShader. base = path without extension."""
    written = 0
    head = ueshader.describe(sh, extra)
    if opts.raw and sh.dxbc_bytes:
        _write(base + (".dxil" if sh.frequency == "DXIL" else ".dxbc"), sh.dxbc_bytes)
        written += 1
    if sh.dxbc is None:
        if sh.frequency == "DXIL":
            _write(base + ".txt", head + "\n\nThis is a Shader Model 6 (DXIL) shader (ray tracing / SM6 path).\n"
                   "The raw container was saved as .dxil. Disassemble it with Microsoft's DXC:\n"
                   "  dxc -dumpbin <file>.dxil\n")
        elif sh.error:
            _write(base + ".error.txt", head + "\n\n" + sh.error + "\n")
        return written
    names = ueshader.UENameProvider(sh, material)
    if opts.asm:
        try:
            _write(base + ".asm", dx.disassemble(sh.dxbc, head))
            written += 1
        except Exception as e:
            _write(base + ".asm.error.txt", traceback.format_exc())
    if opts.hlsl:
        try:
            _write(base + ".hlsl", dx.decompile(sh.dxbc, names, head + "\nDecompiled by LiS Uncook (bit-exact translation of the DXBC)."))
            written += 1
        except Exception:
            _write(base + ".hlsl.error.txt", traceback.format_exc())
    return written


def restore_graph(m, stem, opts):
    """Lift the shader map back into a node graph; write script + preview. Returns report text."""
    try:
        from .graph.restore import restore
        from .graph import script as gs
    except ImportError as e:
        return ("\n-- Restored node graph ---------------------------------------------------------\n"
                "  skipped: %s (install it with:  py -3 -m pip install numpy)\n" % e), None
    try:
        res = restore(m)
    except Exception:
        _write(stem + "_restore.error.txt", traceback.format_exc())
        return "\n-- Restored node graph ---------------------------------------------------------\n  failed (see _restore.error.txt)\n", None
    if res.builder is None or not res.outputs:
        return "\n-- Restored node graph ---------------------------------------------------------\n  " + "; ".join(res.notes or ["nothing to restore"]) + "\n", None
    is_mi = m.class_name != "Material"
    shaders = [s for r in m.resources for s in r.shaders]
    settings = gs.settings_for(m.properties, res, is_mi, shaders)
    if is_mi:
        asset = m.pkg.package_name + "_RestoredGraph"
        title = "Graph restored from the compiled shaders of material instance %s (parent %s)" % (
            m.pkg.package_name, m.properties.get("Parent"))
        extra = "Parameter defaults are this instance's values. Parent: %s" % m.properties.get("Parent")
    else:
        asset = m.pkg.package_name
        title = "Graph restored from the compiled shaders of %s" % m.pkg.package_name
        extra = ""
    if opts.scripts:
        name = "_restored_graph_rebuild.py" if is_mi else "_rebuild.py"
        _write(stem + name, gs.graph_script(res, m, asset, settings, title, extra))
    if not opts.minimal:
        _write(stem + ".graph.html", gs.graph_html(res, title))
    L = ["", "-- Restored node graph ---------------------------------------------------------"]
    L.append("  Source shader : %s / %s   (lifting %s)" % (res.source_shader.type_name, res.source_shader.vertex_factory, res.lift_check))
    L.append("  Shading model : %s" % res.shading_model)
    L.append("  Nodes         : %d" % len(res.builder.nodes))
    for k, v in res.verify.items():
        L.append("  %-24s %s" % (k, "verified (max error %s)" % (("%.2g" % v[1]) if isinstance(v[1], float) else v[1]) if v[0] else "NOT verified: %s" % (v[1],)))
    for k, c in res.constants.items():
        L.append("  %-24s constant %s" % (k, c))
    if res.switches:
        L.append("  Static switches baked in: " + ", ".join("%s=%s" % kv for kv in sorted(res.switches)))
    if res.unresolved:
        L.append("  Unresolved engine inputs: " + ", ".join(res.unresolved))
    for n in res.notes:
        L.append("  note: " + n)
    return "\n".join(L) + "\n", res


def export_material(pkg, exp, outdir, opts):
    m = DecompiledMaterial(pkg, exp)
    stem = os.path.join(outdir, _safe(exp.name))
    graph_txt, restored = restore_graph(m, stem, opts)
    if not opts.minimal:
        _write(stem + ".material.txt", material_report(m) + graph_txt)
    if opts.json:
        data = {"Name": exp.name, "Class": m.class_name, "Properties": m.properties,
                "ShaderMaps": [{"Description": r.description,
                                "UniformExpressions": r.expressions.to_json() if r.expressions else None,
                                "Shaders": [{"Index": k, "Type": s.type_name, "VertexFactory": s.vertex_factory,
                                             "Frequency": s.frequency, "Profile": s.profile,
                                             "UniformBuffers": s.ub_names,
                                             "SHA1": hashlib.sha1(s.dxbc_bytes or b"").hexdigest()}
                                            for k, s in enumerate(r.shaders)]}
                               for r in m.resources]}
        if m.class_name == "Material":
            data["Parameters"] = m.parameter_table()
        _write(stem + ".material.json", json.dumps(data, indent=1, default=_jsonable))
    if opts.scripts:
        try:
            if m.class_name == "Material":
                exprs = []
                for e in pkg.exports:
                    if e.outer == exp.index + 1 and pkg.class_name(e).startswith("MaterialExpression"):
                        try:
                            rr, _ = pkg.export_reader(e)
                            exprs.append((e.name, pkg.class_name(e), read_properties(rr)))
                        except ParseError:
                            pass
                # surviving cooked nodes only (reference); the restored graph is in _rebuild.py
                if restored is None or not opts.minimal:
                    _write(stem + "_cooked_nodes_rebuild.py" if restored is not None else stem + "_rebuild.py",
                           rebuild.material_script(m, exprs))
            else:
                _write(stem + "_rebuild.py", rebuild.instance_script(m))
        except Exception:
            _write(stem + "_rebuild.error.txt", traceback.format_exc())
    n = 0
    if opts.shaders:
        sdir = os.path.join(outdir, _safe(exp.name) + "_Shaders")
        for ri, res in enumerate(m.resources):
            for k, sh in enumerate(res.shaders):
                folder = _safe(sh.vertex_factory or "MaterialShaders")
                fn = "%03d_%s_%s" % (k, _safe(sh.type_name or "Unknown"), _fs(sh))
                if len(m.resources) > 1:
                    fn = "Q%d_" % ri + fn
                extra = ["Material       : %s" % pkg.package_name]
                n += write_shader(sh, os.path.join(sdir, folder, fn), opts, m, extra)
    return m, n


def _package_path(pkg, exp):
    name = pkg.package_name or ""
    if not name.startswith("/"):
        return None
    if name.rsplit("/", 1)[-1] != str(exp.name):
        name = name.rsplit("/", 1)[0] + "/" + str(exp.name)
    return name


def _need_numpy(what):
    try:
        import numpy  # noqa: F401
    except ImportError:
        raise RuntimeError("%s export needs numpy:  py -3 -m pip install numpy pillow" % what)


def export_texture_asset(pkg, exp, outdir, opts):
    _need_numpy("Texture")
    from . import texture
    tex = texture.read_texture(pkg, exp)
    stem = os.path.join(outdir, _safe(exp.name))
    os.makedirs(outdir, exist_ok=True)
    files = texture.export_texture(tex, stem, minimal=opts.minimal)
    if not opts.minimal:
        _write(stem + ".texture.json", json.dumps(tex.info(), indent=1, default=_jsonable))
    pkg_path = _package_path(pkg, exp)
    if opts.scripts and pkg_path and files and tex.cls in ("Texture2D", "TextureCube"):
        from . import assetimport
        img = [f for f in files if f.endswith((".png", ".hdr"))]
        src = files[0] if tex.cube or not img else img[0]
        _write(stem + "_rebuild.py", assetimport.texture_script(pkg_path, tex, src))
    return tex


def export_mesh_asset(pkg, exp, outdir, opts):
    _need_numpy("Mesh")
    from . import fbx, gltf, assetimport, mesh
    cls = pkg.class_name(exp)
    if opts.minimal and cls == "Skeleton":
        return None            # skeletons are recreated by importing their meshes
    m, props = mesh.MESH_CLASSES[cls](pkg, exp)
    stem = os.path.join(outdir, _safe(exp.name))
    if m.materials and opts.content_root and not opts.minimal:
        from . import meshmaterials
        try:
            m.slot_textures = meshmaterials.slot_textures(m, opts.content_root, opts.out_root or outdir)
        except Exception as ex:
            m.notes.append("material textures not resolved: %s" % ex)
    os.makedirs(outdir, exist_ok=True)
    summ = m.summary()
    if getattr(m, "slot_textures", None):
        for mat, st in zip(summ["Materials"], m.slot_textures):
            mat["Textures"] = {k: v["path"] for k, v in st.items()}
    if not opts.minimal:
        _write(stem + (".skeleton.json" if m.kind == "skeleton" else ".mesh.json"),
               json.dumps(summ, indent=1, default=_jsonable))
    if m.kind == "skeleton":
        if m.bones:
            fbx.write_mesh(stem + ".fbx", m)
        return m
    if not m.lods:
        raise RuntimeError("no LOD could be read: %s" % "; ".join(m.notes or ["unknown layout"]))
    fbx.write_mesh(stem + ".fbx", m, 0)
    lod_files = []
    for i in range(1, len(m.lods)):
        fn = "%s_LOD%d.fbx" % (stem, i)
        fbx.write_mesh(fn, m, i)
        lod_files.append(fn)
    if opts.glb:
        gltf.write(stem + ".glb", m, 0)
    pkg_path = _package_path(pkg, exp)
    if opts.scripts and pkg_path:
        _write(stem + "_rebuild.py", assetimport.mesh_script(pkg_path, m, props, stem + ".fbx", lod_files))
    return m


def process_package(path, rel, out_root, opts):
    """Worker: returns dict summary."""
    t0 = time.time()
    if opts.registry_index:
        from . import assetregistry
        assetregistry.load_index(opts.registry_index)
    info = {"file": rel, "ok": False, "classes": [], "shaders": 0, "materials": 0, "error": None}
    del _WRITTEN_SCRIPTS[:]
    try:
        pkg = Package(path)
        outdir = os.path.join(out_root, os.path.dirname(rel))
        stem = os.path.join(outdir, _safe(os.path.splitext(os.path.basename(rel))[0]))
        info["classes"] = sorted({pkg.class_name(e) for e in pkg.exports if e.outer == 0})
        if opts.json:
            _write(stem + ".json", json.dumps(dump_package(pkg), indent=1, default=_jsonable))
        errors = []
        for e in pkg.exports:
            if e.outer != 0:
                continue
            cls = pkg.class_name(e)
            try:
                if cls in MATERIAL_CLASSES:
                    m, n = export_material(pkg, e, outdir, opts)
                    info["materials"] += 1
                    info["shaders"] += n
                elif opts.textures and cls in TEXTURE_CLASSES:
                    export_texture_asset(pkg, e, outdir, opts)
                    info["textures"] = info.get("textures", 0) + 1
                elif opts.meshes and cls in FOLIAGE_CLASSES and opts.scripts:
                    pkg_path = _package_path(pkg, e)
                    if pkg_path:
                        from . import assetimport
                        r, _ = pkg.export_reader(e)
                        _write(os.path.join(outdir, _safe(e.name) + "_rebuild.py"),
                               assetimport.foliage_script(pkg_path, cls, read_properties(r)))
                        info["foliage"] = info.get("foliage", 0) + 1
                elif opts.meshes and cls in MESH_CLASSES:
                    export_mesh_asset(pkg, e, outdir, opts)
                    key = "skeletons" if cls == "Skeleton" else "meshes"
                    info[key] = info.get(key, 0) + 1
            except Exception as ex:
                errors.append("%s %s: %s: %s" % (cls, e.name, type(ex).__name__, ex))
                _write(os.path.join(outdir, _safe(e.name) + ".error.txt"), traceback.format_exc())
        if errors:
            info["error"] = "; ".join(errors)
            info["trace"] = "see *.error.txt next to the output"
        info["ok"] = not errors
        info["assets"] = list(_WRITTEN_SCRIPTS)
    except Exception as e:
        info["error"] = "%s: %s" % (type(e).__name__, e)
        info["trace"] = traceback.format_exc()
    info["seconds"] = round(time.time() - t0, 2)
    return info


# --------------------------------------------------------------------------
def export_global_shader_cache(path, out_root, opts, log=print):
    with open(path, "rb") as f:
        data = f.read()
    magic = data[:4]
    count = struct.unpack_from("<I", data, 4)[0] if len(data) >= 8 else 0
    log("Global shader cache %s: magic=%r, %d shaders declared" % (os.path.basename(path), magic, count))
    shaders = [ueshader.UEShader(off, code) for off, code in ueshader.iter_shader_blobs(data)]
    ueshader.label_shaders(shaders, data, None, 0)
    base_dir = os.path.join(out_root, "_GlobalShaders", _safe(os.path.splitext(os.path.basename(path))[0]))
    index = []
    seen = {}
    for k, sh in enumerate(shaders):
        tn = sh.type_name or "Unknown"
        seen[tn] = seen.get(tn, 0) + 1
        folder = _safe(re.sub(r"<.*", "", tn))
        fn = "%04d_%s_%s" % (k, _safe(tn), _fs(sh))
        write_shader(sh, os.path.join(base_dir, folder, fn), opts, None,
                     ["Source         : %s (record %d)" % (os.path.basename(path), k)])
        index.append({"Index": k, "Type": tn, "Frequency": sh.frequency, "Profile": sh.profile,
                      "UniformBuffers": sh.ub_names, "File": os.path.join(folder, fn),
                      "SHA1": hashlib.sha1(sh.dxbc_bytes or b"").hexdigest(), "Error": sh.error})
        if log and k % 200 == 0:
            log("  global shaders: %d / %d" % (k, len(shaders)))
    _write(os.path.join(base_dir, "_index.json"), json.dumps(index, indent=1))
    lines = ["%-5s %-8s %-10s %s" % ("#", "Freq", "Profile", "Type")]
    lines += ["%-5d %-8s %-10s %s" % (i["Index"], i["Frequency"], i["Profile"], i["Type"]) for i in index]
    _write(os.path.join(base_dir, "_index.txt"), "\n".join(lines) + "\n")
    log("  wrote %d global shaders to %s" % (len(shaders), base_dir))
    return len(shaders)


# --------------------------------------------------------------------------
def find_packages(content_dir):
    for root, dirs, files in os.walk(content_dir):
        dirs.sort()
        for fn in sorted(files):
            if fn.lower().endswith(PACKAGE_EXTS):
                full = os.path.join(root, fn)
                yield full, os.path.relpath(full, content_dir)


def find_global_caches(content_dir):
    """GlobalShaderCache-*.bin lives in Engine/ next to Content; look around."""
    roots = {content_dir, os.path.dirname(content_dir.rstrip("/\\")),
             os.path.dirname(os.path.dirname(content_dir.rstrip("/\\")))}
    found = []
    for r in roots:
        for cand in (r, os.path.join(r, "Engine"), os.path.join(r, "Engine", "GlobalShaderCache")):
            if os.path.isdir(cand):
                for fn in os.listdir(cand):
                    if fn.startswith("GlobalShaderCache") and fn.endswith(".bin"):
                        p = os.path.join(cand, fn)
                        if p not in found:
                            found.append(p)
    for root, dirs, files in os.walk(content_dir):
        for fn in files:
            if fn.startswith("GlobalShaderCache") and fn.endswith(".bin"):
                p = os.path.join(root, fn)
                if p not in found:
                    found.append(p)
    return found


def find_registry(content_dir):
    if not content_dir:
        return None
    c = os.path.abspath(content_dir.rstrip("/\\"))
    for cand in (os.path.join(os.path.dirname(c), "AssetRegistry.bin"), os.path.join(c, "AssetRegistry.bin"),
                 os.path.join(os.path.dirname(os.path.dirname(c)), "AssetRegistry.bin")):
        if os.path.isfile(cand):
            return cand
    return None


def load_registry(path, out_dir, opts, log):
    """Parse AssetRegistry.bin once, write the worker index and a game-wide asset list."""
    from . import assetregistry as AR
    import csv
    t0 = time.time()
    reg = AR.AssetRegistry(path)
    idx = os.path.join(out_dir, "_registry_index.json")
    AR.write_index(reg, idx)
    AR.load_index(idx)
    opts.registry_index = idx
    keys = ("ShadingModel", "BlendMode", "Parent", "Dimensions", "CompressionSettings", "SRGB", "ParentClass")
    with open(os.path.join(out_dir, "_asset_index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("ObjectPath", "Class") + keys)
        for a in sorted(reg.assets, key=lambda a: a.object_path):
            w.writerow((a.object_path, a.asset_class) + tuple(a.tags.get(k, "") for k in keys))
    log("Asset registry: %d assets (%s) in %.1fs -> _asset_index.csv" % (
        len(reg.assets), ", ".join("%d %s" % (v, k) for k, v in sorted(reg.classes().items(), key=lambda x: -x[1])[:4]),
        time.time() - t0))
    return reg


def _src_sig(path):
    """size + mtime of the package and its companion files"""
    base = os.path.splitext(path)[0]
    sig = []
    for ext in (os.path.splitext(path)[1], ".uexp", ".ubulk", ".uptnl"):
        try:
            st = os.stat(base + ext)
            sig.append([ext, st.st_size, st.st_mtime_ns])
        except OSError:
            pass
    return sig


# Bump only when the files written for a package change in a way that needs a re-uncook
# (not with every tool version), so updating the tool doesn't throw away hours of finished work.
OUTPUT_FORMAT = "1.9.0"
# asset classes that got new output after OUTPUT_FORMAT: only packages containing them are redone
CLASS_FORMAT = {"FoliageType_InstancedStaticMesh": "1.9.2"}


def _ver(v):
    try:
        return tuple(int(x) for x in v.split("."))
    except ValueError:
        return (0,)


TOOL_FORMAT = max([OUTPUT_FORMAT] + list(CLASS_FORMAT.values()), key=_ver)


def outdated(rec):
    """True when a package recorded by an earlier run contains a class whose output changed since."""
    fmt = _ver(str(rec.get("format") or str(rec.get("opts_sig", "")).split("|")[0]))
    return any(fmt < _ver(CLASS_FORMAT[c]) for c in rec.get("classes", []) if c in CLASS_FORMAT)


def _opts_sig(opts):
    keys = ("shaders", "asm", "hlsl", "raw", "scripts", "json", "textures", "meshes", "glb")
    return "%s|%s|%s" % (OUTPUT_FORMAT, ",".join("%s=%s" % (k, getattr(opts, k)) for k in keys),
                         bool(opts.registry_index))


def _previous_results(out_dir):
    try:
        with open(os.path.join(out_dir, "_uncook_report.json"), encoding="utf-8") as f:
            return {r["file"]: r for r in json.load(f).get("files", []) if r.get("ok") and r.get("src_sig")}
    except (OSError, ValueError, KeyError):
        return {}


def _global_worker(path, out_root, opts):
    lines = []
    n = export_global_shader_cache(path, out_root, opts, log=lambda m: lines.append(m) if "wrote" in m or "declared" in m else None)
    return n, lines


def run(content_dir, out_dir, opts, log=print, progress=None, cancel=None, extra_files=(), skip_check=None):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    opts.out_root = os.path.abspath(out_dir)
    if content_dir and not opts.content_root:
        opts.content_root = content_dir
    reg_path = opts.registry or find_registry(content_dir) or next(
        (f for f in extra_files if os.path.basename(f).lower() == "assetregistry.bin"), None)
    if reg_path:
        try:
            load_registry(reg_path, out_dir, opts, log)
        except Exception as e:
            log("Asset registry %s could not be read: %s" % (reg_path, e))
    else:
        log("No AssetRegistry.bin found next to Content (optional: improves texture defaults)")
    files = list(find_packages(content_dir)) if content_dir else []
    for f in extra_files:
        if os.path.basename(f).lower() == "assetregistry.bin":
            continue
        if f.lower().endswith(PACKAGE_EXTS):
            files.append((f, os.path.basename(f)))
    log("Found %d packages under %s" % (len(files), content_dir))
    os.makedirs(out_dir, exist_ok=True)
    osig = _opts_sig(opts)
    results = []
    if skip_check is not None:
        todo = []
        for p, rel in files:
            r = skip_check(p, rel)
            if r:
                results.append(dict(r, file=rel, skipped=True, in_project=True))
            else:
                todo.append((p, rel))
        if len(todo) < len(files):
            log("Skipping %d packages already rebuilt and unchanged (use --full to redo them)" % (len(files) - len(todo)))
        files = todo
    if opts.incremental:
        prev = _previous_results(out_dir)
        todo = []
        for p, rel in files:
            r = prev.get(rel)
            if r and r.get("opts_sig") == osig and r.get("src_sig") == _src_sig(p) and not outdated(r):
                r = dict(r, skipped=True)
                results.append(r)
            else:
                todo.append((p, rel))
        if len(todo) < len(files):
            log("Skipping %d packages already uncooked with the same settings (use --full to redo them)"
                % (len(files) - len(todo)))
        files = todo
    done = 0
    total = len(files)
    gfiles = [f for f in extra_files if os.path.basename(f).startswith("GlobalShaderCache")]
    if content_dir:
        for g in find_global_caches(content_dir):
            if g not in gfiles:
                gfiles.append(g)
    if not opts.shaders:
        gfiles = []
    nglobal = 0
    gsigs = {g: [_src_sig(g), osig] for g in gfiles}
    if opts.incremental and gfiles:
        try:
            with open(os.path.join(out_dir, "_uncook_report.json"), encoding="utf-8") as f:
                prev_g = json.load(f).get("summary", {}).get("global_sigs", {})
        except (OSError, ValueError):
            prev_g = {}
        keep = [g for g in gfiles if (prev_g.get(g) or [])[:2] == gsigs[g]]
        if keep:
            log("Skipping %d unchanged global shader cache(s)" % len(keep))
            nglobal += sum(prev_g[g][2] if len(prev_g[g]) > 2 else 0 for g in keep)
            for g in keep:
                gsigs[g] = prev_g[g]
        gfiles = [g for g in gfiles if g not in keep]

    def finish(res, p):
        res["src_sig"] = _src_sig(p)
        res["opts_sig"] = osig
        res["format"] = TOOL_FORMAT
        results.append(res)
        _report(res, log)
        if progress:
            progress(len([r for r in results if not r.get("skipped")]), total)

    if opts.jobs > 1 and (total > 1 or (total and gfiles)):
        with ProcessPoolExecutor(max_workers=opts.jobs) as ex:
            # global shader caches run alongside the packages
            gfuts = {ex.submit(_global_worker, g, out_dir, opts): g for g in gfiles}
            futs = {ex.submit(process_package, p, rel, out_dir, opts): p for p, rel in files}
            for fut in as_completed(futs):
                finish(fut.result(), futs[fut])
                if cancel and cancel():
                    log("Cancelling...")
                    for f in list(futs) + list(gfuts):
                        f.cancel()
                    break
            for fut in as_completed(gfuts):
                if fut.cancelled():
                    continue
                try:
                    n, lines = fut.result()
                    nglobal += n
                    gsigs[gfuts[fut]].append(n)
                    for line in lines:
                        log(line)
                except Exception:
                    log("Global shader cache %s failed:\n%s" % (gfuts[fut], traceback.format_exc()))
    else:
        for p, rel in files:
            if cancel and cancel():
                log("Cancelled.")
                break
            finish(process_package(p, rel, out_dir, opts), p)
        for g in gfiles:
            if cancel and cancel():
                break
            try:
                n = export_global_shader_cache(g, out_dir, opts, log)
                nglobal += n
                gsigs[g].append(n)
            except Exception:
                log("Global shader cache %s failed:\n%s" % (g, traceback.format_exc()))
    ok = sum(1 for r in results if r["ok"])
    mats = sum(r["materials"] for r in results)
    shf = sum(r["shaders"] for r in results)
    ntex = sum(r.get("textures", 0) for r in results)
    nmesh = sum(r.get("meshes", 0) for r in results)
    nskel = sum(r.get("skeletons", 0) for r in results)
    nskip = sum(1 for r in results if r.get("skipped"))
    summary = {"content": content_dir, "output": out_dir, "packages": len(results), "ok": ok, "skipped": nskip,
               "failed": len(results) - ok, "materials": mats, "shader_files": shf,
               "textures": ntex, "meshes": nmesh, "skeletons": nskel,
               "global_shaders": nglobal, "seconds": round(time.time() - t0, 1),
               "global_sigs": {g: v for g, v in gsigs.items() if len(v) > 2},
               "failures": [{"file": r["file"], "error": r["error"]} for r in results if not r["ok"]]}
    _write(os.path.join(out_dir, "_uncook_report.json"), json.dumps({"summary": summary, "files": results}, indent=1))
    log("")
    log("Done in %.1fs: %d/%d packages OK (%d unchanged, skipped), %d materials/instances, %d shader files, %d global shaders, "
        "%d textures, %d meshes, %d skeletons."
        % (summary["seconds"], ok, len(results), nskip, mats, shf, nglobal, ntex, nmesh, nskel))
    if summary["failed"]:
        log("%d packages failed; see _uncook_report.json" % summary["failed"])
    summary["files"] = results
    return summary


def _report(res, log):
    if res["ok"]:
        extra = ""
        parts = []
        if res["materials"]:
            parts.append("%d material(s), %d shader files" % (res["materials"], res["shaders"]))
        for k, one in (("textures", "texture"), ("meshes", "mesh"), ("skeletons", "skeleton"),
                       ("foliage", "foliage type")):
            if res.get(k):
                parts.append("%d %s" % (res[k], (one + "s" if k == "foliage" else k) if res[k] > 1 else one))
        if parts:
            extra = "  [" + ", ".join(parts) + "]"
        log("OK   %s  (%s)%s" % (res["file"], ", ".join(res["classes"]), extra))
    else:
        log("FAIL %s  %s" % (res["file"], res["error"]))
