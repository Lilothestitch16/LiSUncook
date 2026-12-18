"""Attribute recovery for forward-shaded (translucent) base pass shaders.

The engine applies the debug override parameters
    DiffuseColor  = Diffuse  * View.DiffuseOverrideParameter.w  + .xyz
    SpecularColor = Specular * View.SpecularOverrideParameter.w + .xyz
    Normal        = Normal   * View.NormalOverrideParameter.w   + .xyz
    Roughness     = Rough    * View.RoughnessOverrideParameter.y + .x
right where the material inputs end, so they are exact boundary markers.
"""
import numpy as np

from .ir import Ref, ffrom
from .evaluate import ref_val
from .match import Match, material_dependent


def _is_probe(ref, index):
    n = ref.node
    return n.op == "cb" and n.a("probe") and n.a("index") == index


def _lane(ref, c):
    return Ref(ref.node, (ref.comps[c],))


def find_override_inputs(g, index, scale_comp, bias_comps):
    """Return refs X such that  X * probe[scale_comp] + probe[bias_comps]  appears in g."""
    found = []
    for n in g.nodes:
        if n.op != "add":
            continue
        a, b = n.args
        for m, bias in ((a, b), (b, a)):
            if not (_is_probe(bias, index) and all(c == bc for c, bc in zip(bias.comps, bias_comps[:bias.width]))):
                continue
            if m.node.op != "mul":
                continue
            p, q = m.node.args
            for x, s in ((p, q), (q, p)):
                sc = [s.comps[k] for k in m.comps]
                if _is_probe(Ref(s.node, sc), index) and all(c == scale_comp for c in sc):
                    found.append(Ref(x.node, [x.comps[k] for k in m.comps]))
    return found


def _strip(g, ref, ops):
    while ref.node.op in ops and len(ref.node.args) == 1:
        a = ref.node.args[0]
        ref = Ref(a.node, [a.comps[k] for k in ref.comps])
    return ref


def _terms(ref, op):
    n = ref.node
    if n.op == op:
        out = []
        for a in n.args:
            out += _terms(Ref(a.node, [a.comps[k] for k in ref.comps]), op)
        return out
    return [ref]


def find_translucent_attributes(g, lifter, vals):
    out = {}
    memo = {}

    def fv(r):
        return ffrom(ref_val(vals, r)).astype(np.float64)

    diff = find_override_inputs(g, 130, 3, (0, 1, 2))
    spec = find_override_inputs(g, 131, 3, (0, 1, 2))
    norm = find_override_inputs(g, 132, 3, (0, 1, 2))
    rough = find_override_inputs(g, 133, 1, (0,))
    base = metal = None
    if diff:
        d = diff[0]
        # Diffuse = B - B*M  (fxc: add(mul(neg(B), M), B))
        if d.node.op == "add":
            for x, y in (d.node.args, d.node.args[::-1]):
                xr = Ref(x.node, [x.comps[k] for k in d.comps])
                yr = Ref(y.node, [y.comps[k] for k in d.comps])
                if xr.node.op == "mul":
                    for u, v in (xr.node.args, xr.node.args[::-1]):
                        ur = Ref(u.node, [u.comps[k] for k in xr.comps])
                        vr = Ref(v.node, [v.comps[k] for k in xr.comps])
                        if ur.node.op == "neg":
                            inner = Ref(ur.node.args[0].node, [ur.node.args[0].comps[k] for k in ur.comps])
                            if inner == yr and len(set(vr.comps)) == 1:
                                base, metal = yr, _lane(vr, 0)
        if base is None:
            base = d
    if base is not None:
        out["BaseColor"] = Match("BaseColor", ref=_strip(g, base, ("sat",)), graph=g)
    if metal is not None:
        out["Metallic"] = Match("Metallic", ref=_strip(g, metal, ("sat",)), graph=g)
    if spec:
        # look for the 0.08 * Specular term inside SpecularColor
        stack = [spec[0].node]
        seen = set()
        while stack:
            n = stack.pop()
            if n.id in seen:
                continue
            seen.add(n.id)
            if n.op == "mul" and n.width == 1:
                a, b = n.args
                for x, y in ((a, b), (b, a)):
                    if g.is_const(y, float(np.float32(0.08))) and material_dependent(x, memo):
                        out["Specular"] = Match("Specular", ref=_strip(g, x, ("sat",)), graph=g)
            stack.extend(a.node for a in n.args)
    if norm:
        out["Normal"] = Match("Normal", ref=norm[0], graph=g)
    if rough:
        out["Roughness"] = Match("Roughness", ref=_strip(g, rough[0], ("sat",)), graph=g)
    # final colour: (lighting + max(Emissive, 0)) * fog * Opacity
    col = lifter.output(0, [0, 1, 2])
    factors = _terms(col, "mul")
    for f in factors:
        if f.width and len(set(f.comps)) == 1 and material_dependent(f, memo) and f.node.op != "add":
            out["Opacity"] = Match("Opacity", ref=_strip(g, _lane(f, 0), ("sat",)), graph=g)
            break
    for f in factors:
        if f.node.op == "add":
            for t in _terms(f, "add"):
                if t.node.op == "max":
                    a, b = t.node.args
                    for x, y in ((a, b), (b, a)):
                        if g.is_const(y, 0.0) and material_dependent(x, memo):
                            out["EmissiveColor"] = Match("EmissiveColor", ref=Ref(x.node, [x.comps[k] for k in t.comps]), graph=g)
    for k, v in out.items():
        v.flip = (1, 1, 1)
    return out
