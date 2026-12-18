"""Locate material attributes inside a lifted base-pass shader.

For each GBuffer slot we know the engine's encoding f().  The material
attribute is the graph value X with f(X) == slot for every random sample;
we take the most downstream match and then step upstream through engine
ops (saturate, normalize, max) while the match still holds.
"""
import numpy as np

from .ir import Ref, F, ffrom
from .evaluate import ref_val

# GBuffer render targets in this build
RT_SCENE, RT_A, RT_B, RT_C, RT_VELOCITY, RT_D, RT_E = 0, 1, 2, 3, 4, 5, 6
SHADING_MODELS = {0: "Unlit", 1: "DefaultLit", 2: "Subsurface", 3: "PreintegratedSkin", 4: "ClearCoat",
                  5: "SubsurfaceProfile", 6: "TwoSidedFoliage", 7: "Hair", 8: "Cloth", 9: "Eye"}

DEFAULTS = {"BaseColor": (0, 0, 0), "Metallic": 0.0, "Specular": 0.5, "Roughness": 0.5,
            "EmissiveColor": (0, 0, 0), "Opacity": 1.0, "OpacityMask": 1.0, "SubsurfaceColor": (1, 1, 1),
            "CustomData0": 0.0, "CustomData1": 0.0, "PixelDepthOffset": 0.0}


def _sat(x):
    return np.clip(np.nan_to_num(x, nan=0.0), 0, 1)


def _normalize(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def _oct(n):
    s = np.sum(np.abs(n), axis=1, keepdims=True)
    n = n / np.where(s == 0, 1.0, s)
    xy = n[:, :2].copy()
    neg = n[:, 2] <= 0
    sgn = np.where(xy >= 0, 1.0, -1.0)
    xy[neg] = ((1 - np.abs(n[:, [1, 0]])) * sgn)[neg]
    return xy


class AttrSpec:
    def __init__(self, name, rt, comps, f, inv=None, unwrap=("sat",), tol=2e-3, width=None, default=None):
        self.name = name
        self.rt = rt
        self.comps = comps
        self.f = f
        self.inv = inv
        self.unwrap = unwrap
        self.tol = tol
        self.width = width or len(comps)
        self.default = default


def specs_for(sm_id, quantities, flip=(1, 1, 1)):
    T, B, N = quantities.get("_TBN", (None, None, None))
    s_ = quantities.get("TwoSidedSign")
    if T is not None and s_ is not None:
        T, B, N = [v * (s_ if f == -1 else 1) for v, f in zip((T, B, N), flip)]

    def tangent_to_world(x):
        t = _normalize(x)
        return _normalize(t[:, 0:1] * T + t[:, 1:2] * B + t[:, 2:3] * N)

    sat = lambda x: _sat(x)
    s = [
        AttrSpec("BaseColor", RT_C, [0, 1, 2], sat, lambda c: c),
        AttrSpec("Specular", RT_B, [1], sat, lambda c: c),
        AttrSpec("Roughness", RT_B, [2], sat, lambda c: c),
        AttrSpec("EmissiveColor", RT_SCENE, [0, 1, 2], lambda x: np.maximum(x, 0), lambda c: c, unwrap=("max",)),
    ]
    if T is not None:
        s.append(AttrSpec("Normal", RT_A, [0, 1, 2], lambda x: tangent_to_world(x) * 0.5 + 0.5, None,
                          unwrap=("mul", "sat"), tol=3e-3, default=(0.0, 0.0, 1.0)))
    if sm_id == 9:  # Eye
        s.append(AttrSpec("CustomData1", RT_B, [0], sat, lambda c: c))
        s.append(AttrSpec("CustomData0", RT_D, [3], lambda x: 1 - _sat(x), lambda c: 1 - c))
        if T is not None:
            s.append(AttrSpec("ClearCoatBottomNormal", RT_D, [1, 2], lambda x: _oct(tangent_to_world(x)) * 0.5 + 0.5,
                              None, unwrap=("mul",), tol=3e-3, width=3, default=(0.0, 0.0, 1.0)))
    else:
        s.append(AttrSpec("Metallic", RT_B, [0], sat, lambda c: c))
    if sm_id in (2, 3, 6, 8):
        s.append(AttrSpec("SubsurfaceColor", RT_D, [0, 1, 2], lambda x: np.sqrt(_sat(x)), lambda c: c * c,
                          unwrap=("sat",)))
    if sm_id in (2, 3):
        s.append(AttrSpec("Opacity", RT_D, [3], sat, lambda c: c))
    if sm_id == 8:
        s.append(AttrSpec("CustomData0", RT_D, [3], sat, lambda c: c))
    if sm_id == 4:
        s.append(AttrSpec("CustomData0", RT_D, [0], sat, lambda c: c))
        s.append(AttrSpec("CustomData1", RT_D, [1], sat, lambda c: c))
    if sm_id == 7:  # Hair (LiS engine: xy = vertex normal, z/w hold the 2nd specular lobe)
        s.append(AttrSpec("CustomData0", RT_D, [2], sat, lambda c: c))
        s.append(AttrSpec("CustomData1", RT_D, [3], sat, lambda c: c))
    return s


class Match:
    def __init__(self, name, ref=None, const=None, graph=None, note=None):
        self.name = name
        self.ref = ref
        self.const = const
        self.graph = graph
        self.note = note

    def __repr__(self):
        if self.ref is not None:
            return "<%s = N%d%s>" % (self.name, self.ref.node.id, list(self.ref.comps))
        return "<%s = const %s>" % (self.name, self.const)


def _close(a, b, tol):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False
    both_nan = np.isnan(a) & np.isnan(b)
    with np.errstate(all="ignore"):
        ok = both_nan | (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(b)))
    return bool(ok.all())


def material_dependent(ref, memo):
    """True if a value depends on material parameters or material textures."""
    n = ref.node
    if n.id in memo:
        return memo[n.id]
    if n.op in ("mvec", "mscal"):
        r = True
    elif n.op == "sample":
        r = n.a("mtex") is not None or any(material_dependent(a, memo) for a in n.args)
    else:
        r = any(material_dependent(a, memo) for a in n.args)
    memo[n.id] = r
    return r


def find_attributes(g, lifter, vals, env, sm_id, quantities, two_sided=False):
    flips = [(1, 1, 1)]
    if two_sided and quantities.get("TwoSidedSign") is not None:
        flips = [(1, 1, -1), (1, -1, -1), (-1, -1, -1), (1, 1, 1)]
    best_out = None
    for flip in flips:
        out = _find_attributes(g, lifter, vals, env, sm_id, quantities, flip)
        bad = [k for k, v in out.items() if v.note]
        if best_out is None or len(bad) < best_out[0]:
            best_out = (len(bad), out, flip)
        if not bad:
            break
    for v in best_out[1].values():
        v.flip = best_out[2]
    return best_out[1]


def _find_attributes(g, lifter, vals, env, sm_id, quantities, flip):
    out = {}
    fvals = {}

    def fv(ref):
        return ffrom(ref_val(vals, ref)).astype(np.float64)

    memo = {}
    nodes = [n for n in g.nodes if n.op not in ("const",)]
    for spec in specs_for(sm_id, quantities, flip):
        slot = lifter.output(spec.rt, spec.comps)
        target = fv(slot)
        if np.all(np.isnan(target)):
            continue
        const = np.allclose(target, target[:1], atol=1e-6, equal_nan=True)
        if const:
            if spec.inv is not None:
                c = spec.inv(target[0])
                out[spec.name] = Match(spec.name, const=[float(x) for x in np.atleast_1d(c)], graph=g)
            continue
        if spec.default is not None:
            dv = np.tile(np.array(spec.default, dtype=np.float64), (target.shape[0], 1))
            try:
                if _close(spec.f(dv), target, spec.tol):
                    continue
            except Exception:
                pass
        best = None
        k = spec.width
        if spec.default is not None and quantities.get("_TBN") is not None:
            for cand in tbn_candidates(g, slot, vals, quantities, flip):
                from .evaluate import eval_graph as _eg
                vals.update(_eg(g, env, needed=[cand]))
                try:
                    if _close(spec.f(fv(cand)), target, spec.tol):
                        best = cand
                        break
                except Exception:
                    pass
        for n in ([] if best is not None else reversed(nodes)):
            if n.width < k:
                continue
            combos = [tuple(range(k))] if k > 1 else [(c,) for c in range(n.width)]
            for comps in combos:
                ref = Ref(n, comps)
                if not material_dependent(ref, memo):
                    continue
                try:
                    pred = spec.f(fv(ref))
                except Exception:
                    continue
                if _close(pred, target, spec.tol):
                    best = ref
                    break
            if best is not None:
                break
        if best is None:
            out[spec.name] = Match(spec.name, note="not recovered (no matching value)", graph=g)
            continue
        # walk upstream through engine wrapper ops
        moved = True
        while moved:
            moved = False
            bn = best.node
            if bn.op not in spec.unwrap:
                continue
            for a in bn.args:
                if a.width != bn.width:
                    continue
                cand = Ref(a.node, [a.comps[c] for c in best.comps])
                if cand.node.op == "const":
                    continue
                try:
                    if _close(spec.f(fv(cand)), target, spec.tol) and material_dependent(cand, memo):
                        best = cand
                        moved = True
                        break
                except Exception:
                    pass
        out[spec.name] = Match(spec.name, ref=best, graph=g)
    return out


def tbn_candidates(g, slot, vals, q, flip=(1, 1, 1)):
    """Find a*T + b*B + c*N sums in the slot's cone and return vec(a, b, c) refs."""
    T, B, N = q["_TBN"]
    s_ = q.get("TwoSidedSign")
    basis = [T, B, N]
    if s_ is not None:
        basis += [v * s_ for v in (T, B, N)]

    def val(ref):
        return ffrom(ref_val(vals, ref)).astype(np.float64)

    def which_basis(ref):
        if ref.width != 3 or ref.node.id not in vals:
            return None
        v = val(ref)
        for i, b in enumerate(basis):
            if _close(v, b, 1e-4):
                return i % 3
        return None

    def terms(ref, out):
        n = ref.node
        if n.op == "add" and ref.comps == tuple(range(n.width)):
            for a in n.args:
                terms(a, out)
        else:
            out.append(ref)
        return out

    found = []
    seen = set()
    stack = [slot.node]
    while stack:
        n = stack.pop()
        if n.id in seen:
            continue
        seen.add(n.id)
        stack.extend(a.node for a in n.args)
        if n.op != "add" or n.width != 3:
            continue
        coef = [None, None, None]
        ok = True
        for t in terms(n.ref(), []):
            tn = t.node
            if tn.op != "mul":
                ok = False
                break
            a, b = tn.args
            hit = False
            for x, y in ((a, b), (b, a)):
                i = which_basis(Ref(x.node, [x.comps[c] for c in t.comps]))
                yc = [y.comps[c] for c in t.comps]
                if i is not None and len(set(yc)) == 1 and coef[i] is None:
                    coef[i] = Ref(y.node, (yc[0],))
                    hit = True
                    break
            if not hit:
                ok = False
                break
        if ok and sum(c is not None for c in coef) >= 2:
            sc = [c if c is not None else g.const([0.0]) for c in coef]
            found.append((n.id, g.vec(sc)))
    found.sort(key=lambda t: -t[0])
    return [f for _, f in found]


def find_pixel_depth_offset(g, lifter, memo=None):
    d = lifter.regs.get(("depth", 0, 0))
    if d is None:
        return None
    memo = memo or {}
    best = None
    seen = set()
    stack = [d.node]
    while stack:
        n = stack.pop()
        if n.id in seen:
            continue
        seen.add(n.id)
        if n.op == "max":
            a, b = n.args
            for x, y in ((a, b), (b, a)):
                if g.is_const(y, 0.0) and material_dependent(x, memo):
                    if best is None or n.id > best[0]:
                        best = (n.id, x)
        for a in n.args:
            stack.append(a.node)
    return best[1] if best else None


def find_opacity_mask(g, lifter, memo=None):
    memo = memo or {}
    for conds, m in lifter.discards:
        n = m.node
        if n.op != "cmp" or n.a("op") != "lt":
            continue
        a, b = n.args
        if g.is_const(b):
            clip = g.const_vals(b)[0]
            x = a
            if x.node.op == "add":
                p, q = x.node.args
                for u, v in ((p, q), (q, p)):
                    if g.is_const(v):
                        clip = -g.const_vals(v)[0]
                        x = u
                        break
            if material_dependent(x, memo):
                return x, clip
    return None


def shading_model_id(lifter, vals):
    r = lifter.output(RT_B, [3])
    v = ffrom(ref_val(vals, r))[:, 0]
    if not np.allclose(v, v[0]):
        return None
    return int(round(float(v[0]) * 255)) & 0xF


def find_ambient_occlusion(g, lifter, memo=None):
    """GBufferC.a = log2(IndirectIrradiance * AO + 1/256) / 16 + 0.5 (+ dither) in lightmapped variants."""
    memo = memo if memo is not None else {}
    emem = {}
    try:
        root = lifter.output(RT_C, [3])
    except Exception:
        return None
    best = None
    seen = set()
    stack = [root.node]
    while stack:
        n = stack.pop()
        if n.id in seen:
            continue
        seen.add(n.id)
        if n.op == "log2" and n.width == 1:
            inner = n.args[0]
            if inner.node.op == "add":
                for t in inner.node.args:
                    if t.node.op == "mul" and t.node.width == 1:
                        a, b = t.node.args
                        for f in (a, b):
                            ms = _multibounce_ao(f)
                            if ms is not None:
                                best = ms
                        if best is not None:
                            break
                        ea, eb = engine_lighting(a, emem), engine_lighting(b, emem)
                        da, db = material_dependent(a, memo), material_dependent(b, memo)
                        if da and not ea and eb:
                            best = a
                        elif db and not eb and ea:
                            best = b
        stack.extend(a.node for a in n.args)
    if best is not None and best.node.op == "sat":
        a = best.node.args[0]
        best = Ref(a.node, [a.comps[k] for k in best.comps])
    return best


def engine_lighting(ref, memo):
    """True if a value reads engine textures/buffers (lightmaps, volumetric lightmap, SH)."""
    n = ref.node
    if n.id in memo:
        return memo[n.id]
    if n.op in ("load", "cb_dyn"):
        r = True
    elif n.op == "sample":
        r = n.a("mtex") is None or any(engine_lighting(a, memo) for a in n.args)
    elif n.op == "cb":
        r = n.a("ub") not in ("View",) or n.a("index") >= 140
    else:
        r = any(engine_lighting(a, memo) for a in n.args)
    memo[n.id] = r
    return r


def _multibounce_ao(f):
    """max(AO, ((AO*a + b)*AO + c)*AO)  ->  AO"""
    n = f.node
    if n.op != "max" or n.width != 1:
        return None
    x, y = n.args
    for s, m in ((x, y), (y, x)):
        if m.node.op == "mul" and any(a.node is s.node and a.comps == s.comps for a in m.node.args):
            return s
    return None
