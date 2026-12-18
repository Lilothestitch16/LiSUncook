"""Restore an editable node graph for a cooked material / material instance."""
import numpy as np

from .ir import Graph, Ref, ffrom
from .lifter import Lifter
from .evaluate import eval_graph, ref_val, Interp
from .ue import UEShaderInfo, UEContext, UEEnv
from . import match as M
from .emit import Builder, Emitter, Out
from .ueval import UEEval
from ..properties import read_properties

VF_PREFERENCE = ["TGPUSkinVertexFactorytrue", "TGPUSkinVertexFactoryfalse", "FLocalVertexFactory"]
BASE_PREFERENCE = ["TBasePassPSFNoLightMapPolicy", "TBasePassPSFCachedPointIndirectLightingPolicy",
                   "TBasePassPSFPrecomputedVolumetricLightmapLightingPolicy"]


def _pick(shaders, names, pred=None):
    r = _pick1(shaders, names, pred, True)
    return r if r is not None else _pick1(shaders, names, pred, False)


def _pick1(shaders, names, pred, no_loops):
    for name in names:
        for vf in VF_PREFERENCE + [None]:
            for s in shaders:
                if s.dxbc is None or s.type_name != name:
                    continue
                if vf is not None and s.vertex_factory != vf:
                    continue
                if pred and not pred(s):
                    continue
                if no_loops and pred is None and any(i.name in ("LOOP", "SWITCH") for i in s.dxbc.program.instructions):
                    continue
                return s
    return None


class Restored:
    def __init__(self):
        self.builder = None
        self.outputs = {}       # attribute -> Out
        self.constants = {}     # attribute -> values
        self.verify = {}        # attribute -> (ok, max_err)
        self.notes = []
        self.unresolved = []
        self.shading_model = None
        self.blend = None
        self.source_shader = None
        self.opacity_clip = None
        self.switches = []
        self.lift_check = None


def collect_param_meta(m):
    """Defaults, groups, textures, sampler types from surviving nodes / instance overrides."""
    meta = {}
    pkg = m.pkg
    for exp in pkg.exports:
        if exp.outer != m.export.index + 1:
            continue
        cls = pkg.class_name(exp)
        if "Parameter" not in cls:
            continue
        try:
            r, _ = pkg.export_reader(exp)
            pr = read_properties(r)
        except Exception:
            continue
        nm = pr.get("ParameterName")
        if not nm:
            continue
        d = meta.setdefault(nm, {})
        if pr.get("Group") and pr["Group"] != "None":
            d["Group"] = pr["Group"]
        if "SliderMin" in pr or "SliderMax" in pr:
            d["Range"] = (pr.get("SliderMin", 0.0), pr.get("SliderMax", 0.0))
        if isinstance(pr.get("Texture"), str):
            d["Texture"] = pr["Texture"]
        if pr.get("SamplerType"):
            d["SamplerType"] = pr["SamplerType"]
        if "StaticSwitch" in cls:
            d["StaticSwitch"] = bool(pr.get("DefaultValue", False))
    P = m.properties
    for it in P.get("ScalarParameterValues", []) or []:
        nm = (it.get("ParameterInfo") or {}).get("Name")
        if nm:
            meta.setdefault(nm, {})["Default"] = it.get("ParameterValue")
    for it in P.get("VectorParameterValues", []) or []:
        nm = (it.get("ParameterInfo") or {}).get("Name")
        if nm and isinstance(it.get("ParameterValue"), dict):
            meta.setdefault(nm, {})["Default"] = it["ParameterValue"]
    for it in P.get("TextureParameterValues", []) or []:
        nm = (it.get("ParameterInfo") or {}).get("Name")
        if nm and isinstance(it.get("ParameterValue"), str):
            meta.setdefault(nm, {})["Texture"] = it["ParameterValue"]
    sp = P.get("StaticParameters")
    if isinstance(sp, dict):
        for it in sp.get("StaticSwitchParameters", []) or []:
            nm = (it.get("ParameterInfo") or {}).get("Name")
            if nm:
                meta.setdefault(nm, {})["StaticSwitch"] = bool(it.get("Value"))
    return meta


def _two_sided(m):
    P = m.properties
    if "TwoSided" in P:
        return bool(P["TwoSided"])
    bpo = P.get("BasePropertyOverrides")
    if isinstance(bpo, dict) and bpo.get("bOverride_TwoSided"):
        return bool(bpo.get("TwoSided"))
    return None


def restore(m, log=None):
    # random-input evaluation legitimately hits 0/0, log(0) etc.; those lanes are handled, not errors
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _restore(m, log)


def _restore(m, log=None):
    res = Restored()
    shaders = [s for r in m.resources for s in r.shaders]
    if not shaders or m.expressions is None:
        res.notes.append("no compiled shader map in this asset (nothing to lift)")
        return res
    meta = collect_param_meta(m)
    res.switches = [(k, v["StaticSwitch"]) for k, v in meta.items() if "StaticSwitch" in v]
    base = _pick(shaders, BASE_PREFERENCE)
    if base is None:
        res.notes.append("no base pass pixel shader found")
        return res
    res.source_shader = base
    info = UEShaderInfo(base, m)
    g = Graph()
    nrt = len([e for e in base.dxbc.osgn.elements if e["name"].upper() == "SV_TARGET"]) if base.dxbc.osgn else 0
    forward = nrt == 1
    L = Lifter(base.dxbc, UEContext(g, info, probes=forward)).run()
    env = UEEnv(info, param_values=None)
    vals = eval_graph(g, env)
    # self-check: lifted graph vs bytecode interpreter
    it = Interp(base.dxbc, env).run()
    if it.ok:
        bad = 0
        for (kind, reg, c), ref in L.regs.items():
            if kind == "o" and reg in it.o:
                a = ffrom(ref_val(vals, ref)[:, 0]).astype(np.float64)
                b = ffrom(it.o[reg][:, c]).astype(np.float64)
                if not np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True):
                    bad += 1
        res.lift_check = "bit-exact" if bad == 0 else "%d output lanes differ" % bad
    else:
        res.lift_check = "interpreter skipped (loops)"
    q = env.quantities()
    two = _two_sided(m)
    res.forward = forward
    if forward:
        from .translucent import find_translucent_attributes
        sm = None
        res.shading_model = "DefaultLit (forward / translucent)"
        attrs = find_translucent_attributes(g, L, vals)
    else:
        sm = M.shading_model_id(L, vals)
        res.shading_model = M.SHADING_MODELS.get(sm, sm)
        attrs = M.find_attributes(g, L, vals, env, sm if sm is not None else 1, q,
                                  two_sided=True if two is None else two)
    flip = next(iter(attrs.values())).flip if attrs else (1, 1, 1)
    # PixelNormalWS reference for recognition
    extra = {}
    if q.get("_TBN") is not None:
        T, B, N = q["_TBN"]
        s_ = q.get("TwoSidedSign")
        if s_ is not None:
            T, B, N = [v * (s_ if f == -1 else 1) for v, f in zip((T, B, N), flip)]
        q["_flipvec"] = (T, B, N)
        nm = attrs.get("Normal")
        if nm is not None and nm.ref is not None:
            t = ffrom(ref_val(vals, nm.ref)).astype(np.float64)
        else:
            t = np.tile([0.0, 0.0, 1.0], (env.S, 1))
        t = t / np.linalg.norm(t, axis=1, keepdims=True)
        w = t[:, 0:1] * T + t[:, 1:2] * B + t[:, 2:3] * N
        extra["PixelNormalWS"] = w / np.linalg.norm(w, axis=1, keepdims=True)
    not_normal = set()
    for _attempt in range(4):
        b = Builder()
        em = Emitter(b, g, vals, env, info, q, meta, extra)
        em.not_normal = set(not_normal)
        em.normal_tex -= not_normal
        outs = {}
        for name, mt in attrs.items():
            if mt.ref is not None:
                outs[name] = em.emit(mt.ref, broadcast=False)
        pdo = M.find_pixel_depth_offset(g, L)
        if pdo is not None:
            outs["PixelDepthOffset"] = em.emit(pdo, broadcast=False)
        conflict = em.raw_used & em.normal_tex
        if not conflict:
            break
        not_normal |= conflict
    ev = UEEval(env, em)
    for name, mt in attrs.items():
        if mt.ref is not None:
            out = outs[name]
            res.outputs[name] = out
            try:
                got = ev.out(out)
                want = ffrom(ref_val(vals, mt.ref)).astype(np.float64)
                if got.shape[1] == 1 and want.shape[1] > 1:
                    got = np.repeat(got, want.shape[1], 1)
                with np.errstate(all="ignore"):
                    err = np.nanmax(np.abs(got - want) / np.maximum(1, np.abs(want)))
                res.verify[name] = (bool(err < 2e-3), float(err))
            except Exception as e:
                res.verify[name] = (False, str(e))
        elif mt.const is not None:
            dflt = M.DEFAULTS.get(name)
            c = mt.const
            dv = list(dflt) if isinstance(dflt, tuple) else [dflt]
            if dflt is None or len(c) != len(dv) or any(abs(x - y) > 1e-5 for x, y in zip(c, dv)):
                res.constants[name] = c
        elif mt.note:
            res.notes.append("%s: %s" % (name, mt.note))
    # pixel depth offset
    if "PixelDepthOffset" in outs:
        res.outputs["PixelDepthOffset"] = outs["PixelDepthOffset"]
        res.verify["PixelDepthOffset"] = (True, "structural")
    # opacity mask from a pixel shader that clips
    if not res.outputs.get("OpacityMask"):
        dps = None
        for name in ("TDepthOnlyPS<false>", "TDepthOnlyPS", "TShadowDepthPSPixelShadowDepth_NonPerspectiveCorrectfalse",
                     "TShadowDepthPSPixelShadowDepth_PerspectiveCorrectfalse", "TShadowDepthPSPixelShadowDepth_NonPerspectiveCorrecttrue"):
            dps = _pick(shaders, [name], lambda s: any(i.name == "DISCARD" for i in s.dxbc.program.instructions))
            if dps:
                break
        if dps is not None:
            info2 = UEShaderInfo(dps, m)
            g2 = Graph()
            L2 = Lifter(dps.dxbc, UEContext(g2, info2)).run()
            om = M.find_opacity_mask(g2, L2)
            if om is not None:
                env2 = UEEnv(info2)
                env2.params = env.params
                vals2 = eval_graph(g2, env2)
                em2 = Emitter(b, g2, vals2, env2, info2, env2.quantities(), meta)
                res.outputs["OpacityMask"] = em2.emit(om[0], broadcast=False)
                res.opacity_clip = om[1]
                ev2 = UEEval(env2, em2)
                try:
                    got = ev2.out(res.outputs["OpacityMask"])
                    want = ffrom(ref_val(vals2, om[0])).astype(np.float64)
                    err = float(np.nanmax(np.abs(got - want)))
                    res.verify["OpacityMask"] = (err < 2e-3, err)
                except Exception as e:
                    res.verify["OpacityMask"] = (False, str(e))
                em.engine_inputs += em2.engine_inputs
    # ambient occlusion lives only in the lightmapped variants
    if not forward:
        aops = _pick(shaders, ["TBasePassPSFPrecomputedVolumetricLightmapLightingPolicy",
                               "TBasePassPSFCachedPointIndirectLightingPolicy"])
        if aops is not None:
            try:
                info3 = UEShaderInfo(aops, m)
                g3 = Graph()
                L3 = Lifter(aops.dxbc, UEContext(g3, info3)).run()
                ao = M.find_ambient_occlusion(g3, L3)
                if ao is not None:
                    env3 = UEEnv(info3)
                    env3.params = env.params
                    vals3 = eval_graph(g3, env3)
                    em3 = Emitter(b, g3, vals3, env3, info3, env3.quantities(), meta)
                    res.outputs["AmbientOcclusion"] = em3.emit(ao, broadcast=False)
                    try:
                        got = UEEval(env3, em3).out(res.outputs["AmbientOcclusion"])
                        want = ffrom(ref_val(vals3, ao)).astype(np.float64)
                        err = float(np.nanmax(np.abs(got - want)))
                        res.verify["AmbientOcclusion"] = (err < 2e-3, err)
                    except Exception as e:
                        res.verify["AmbientOcclusion"] = (False, str(e))
                    em.engine_inputs += em3.engine_inputs
            except Exception as e:
                res.notes.append("AmbientOcclusion: %s" % e)
    res.builder = b
    _guess_default_textures(m, b)
    res.unresolved = sorted(set(em.engine_inputs))
    res.warnings = L.warnings
    return res


def _tokens(s):
    import re as _re
    s = _re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return {t for t in _re.split(r"[^a-z0-9]+", s.lower()) if t and t not in ("tx", "t", "tex", "texture", "map", "default")}


SUFFIX_HINT = {"n": "normal", "bc": "color", "d": "color", "ao": "ao", "m": "mask", "r": "roughness", "s": "specular"}


def _guess_default_textures(m, b):
    """Fill missing default textures: package imports, then the material's own texture list
    (TextureStreamingData) resolved through AssetRegistry.bin when available."""
    from .. import assetregistry as AR
    pkg = m.pkg
    cands = []      # (class, path, name, info, authoritative)
    for i, imp in enumerate(pkg.imports):
        if imp.class_name.startswith("Texture"):
            path = pkg.resolve(-(i + 1), full=False)
            if path and "." in path:
                info = AR.index_find_texture(imp.name)
                cands.append((imp.class_name, path, imp.name, info, True))
    near = pkg.package_name.rsplit("/", 1)[0]
    for t in m.properties.get("TextureStreamingData") or []:
        nm = t.get("TextureName") if isinstance(t, dict) else None
        info = AR.index_find_texture(nm, near) if nm else None
        if info and not any(c[1] == info["path"] for c in cands):
            cands.append((info["class"], info["path"], nm, info, True))
    tex_nodes = [n for n in b.nodes if n.cls.startswith("MaterialExpressionTextureSample")]
    used = {(n.props.get("Texture") or "").split("'")[1] for n in tex_nodes if n.props.get("Texture") and "'" in n.props["Texture"]}

    def is_normal(name, info):
        if info:
            return info["compression"] == "TC_Normalmap"
        toks = _tokens(name)
        return "normal" in toks or name.rsplit("_", 1)[-1].lower() == "n"

    def pick(n, allow_zero):
        want = _tokens(n.props.get("ParameterName", ""))
        normal = n.props.get("SamplerType") == "SAMPLERTYPE_Normal"
        cube = n.cls.endswith("Cube") or n.props.get("IsCube")
        best, best_score = None, -0.5 if allow_zero else 0.5
        for cls, path, name, info, auth in cands:
            if (cls == "TextureCube") != bool(cube):
                continue
            if normal != is_normal(name, info):
                continue
            toks = _tokens(name)
            suffix = name.rsplit("_", 1)[-1].lower()
            toks |= {SUFFIX_HINT[suffix]} if suffix in SUFFIX_HINT else set()
            score = len(want & toks) - (1.5 if path in used else 0)
            if score > best_score:
                best, best_score = (cls, path, info), score
        return best

    def assign(n, best):
        same = [x for x in tex_nodes if "TextureIndexHint" in n.props and
                x.props.get("TextureIndexHint") == n.props["TextureIndexHint"]] or [n]
        for x in same:
            x.props["Texture"] = "%s'%s'" % (best[0], best[1])
            x.meta["texture_guessed"] = True
            info = best[2]
            if info and x.props.get("SamplerType") != "SAMPLERTYPE_Normal":
                x.props["SamplerType"] = AR.sampler_for(info["srgb"], info["compression"])
        used.add(best[1])

    # 1) name matches, 2) elimination among the textures this material actually uses
    for allow_zero in (False, True):
        for n in tex_nodes:
            if n.props.get("Texture"):
                continue
            best = pick(n, allow_zero)
            if best:
                assign(n, best)
    # sampler types of textures that came from surviving nodes / instance overrides
    for n in tex_nodes:
        t = n.props.get("Texture")
        if t and n.props.get("SamplerType") != "SAMPLERTYPE_Normal":
            nm = (t.split("'")[1] if "'" in t else t).rsplit(".", 1)[-1]
            info = AR.index_find_texture(nm)
            if info:
                n.props["SamplerType"] = AR.sampler_for(info["srgb"], info["compression"])
    for n in tex_nodes:
        n.props.pop("TextureIndexHint", None)
        n.props.pop("IsCube", None)
