"""Turn lifted IR sub-graphs into Unreal material expression nodes."""
import math
import re

import numpy as np

from .ir import Ref, Graph, F, U, ffrom, fbits
from .evaluate import ref_val, _eval_node
from .ue import uexpr_width

SWZ = "RGBA"


ELEMENTWISE = {"add", "mul", "div", "min", "max", "neg", "abs", "sat", "sqrt", "rsq", "rcp", "exp2", "log2",
               "frc", "floor", "ceil", "round", "trunc", "sin", "cos", "select", "cmp", "and", "or", "xor", "not",
               "iadd", "imul", "ishl", "ishr", "ushr", "ineg", "imax", "imin", "umax", "umin", "itof", "utof",
               "ftoi", "ftou", "iabs", "udiv", "urem", "imad", "umad", "ddx", "ddy"}


class UENode:
    __slots__ = ("idx", "cls", "props", "inputs", "outputs", "note", "ir", "meta", "key")

    def __init__(self, cls, props=None, inputs=None, note=None):
        self.cls = cls
        self.props = props or {}
        self.inputs = inputs or {}
        self.outputs = {}
        self.note = note
        self.ir = None
        self.meta = {}
        self.idx = -1


class Out(tuple):
    """(node, output name, width)"""
    __slots__ = ()

    def __new__(cls, node, name, width):
        return tuple.__new__(cls, (node, name, width))

    node = property(lambda s: s[0])
    name = property(lambda s: s[1])
    width = property(lambda s: s[2])


MULTI_OUT = {
    "MaterialExpressionTextureSampleParameter2D": {"RGB": (0, 1, 2), "R": (0,), "G": (1,), "B": (2,), "A": (3,), "RGBA": (0, 1, 2, 3)},
    "MaterialExpressionTextureSampleParameterCube": {"RGB": (0, 1, 2), "R": (0,), "G": (1,), "B": (2,), "A": (3,), "RGBA": (0, 1, 2, 3)},
    "MaterialExpressionTextureSample": {"RGB": (0, 1, 2), "R": (0,), "G": (1,), "B": (2,), "A": (3,), "RGBA": (0, 1, 2, 3)},
    "MaterialExpressionVectorParameter": {"": (0, 1, 2), "R": (0,), "G": (1,), "B": (2,), "A": (3,)},
}


def _f(v):
    return float(np.float32(v))


def const_values(o):
    p = o.node.props
    c = o.node.cls[18:]
    if c == "Constant":
        return [p["R"]]
    if c == "Constant2Vector":
        return [p["R"], p["G"]]
    k = p["Constant"]
    return [k["R"], k["G"], k["B"], k["A"]][:3 if c == "Constant3Vector" else 4]


class Builder:
    def __init__(self):
        self.nodes = []
        self._dedupe = {}
        self.notes = []

    def mk(self, cls, props=None, inputs=None, note=None, unique=False):
        props = props or {}
        inputs = inputs or {}
        key = None
        if not unique:
            key = (cls, tuple(sorted((k, repr(v)) for k, v in props.items())),
                   tuple(sorted((k, (o.node.idx, o.name)) for k, o in inputs.items())))
            n = self._dedupe.get(key)
            if n is not None:
                return n
        n = UENode(cls, props, inputs, note)
        n.idx = len(self.nodes)
        self.nodes.append(n)
        if key is not None:
            self._dedupe[key] = n
        return n

    # helpers ----------------------------------------------------------------
    def const(self, vals):
        vals = [_f(v) for v in vals]
        if len(vals) == 1:
            n = self.mk("MaterialExpressionConstant", {"R": vals[0]})
        elif len(vals) == 2:
            n = self.mk("MaterialExpressionConstant2Vector", {"R": vals[0], "G": vals[1]})
        elif len(vals) == 3:
            n = self.mk("MaterialExpressionConstant3Vector", {"Constant": {"R": vals[0], "G": vals[1], "B": vals[2], "A": 0.0}})
        else:
            n = self.mk("MaterialExpressionConstant4Vector", {"Constant": {"R": vals[0], "G": vals[1], "B": vals[2], "A": vals[3]}})
        return Out(n, "", len(vals))

    def op2(self, cls, a, b, width=None):
        n = self.mk(cls, {}, {"A": a, "B": b})
        return Out(n, "", width or max(a.width, b.width))

    def op1(self, cls, a, props=None, width=None):
        n = self.mk(cls, props or {}, {"Input": a})
        return Out(n, "", width or a.width)

    def swizzle(self, out, comps):
        comps = tuple(comps)
        w = out.width
        cls = out.node.cls
        if cls in MULTI_OUT and out.name in ("RGBA", "_FULL"):
            table = MULTI_OUT[cls]
            for name, cc in table.items():
                if cc == comps:
                    return Out(out.node, name, len(comps))
            if len(set(comps)) == 1:
                return self.swizzle(out, comps[:1])
            parts = [self.swizzle(out, (c,)) for c in comps]
            return self.append_all(parts)
        if comps == tuple(range(w)):
            return out
        if w == 1:
            return out if len(comps) == 1 else self.append_all([out] * len(comps))
        if len(set(comps)) == 1:
            c = comps[0]
            return Out(self.mk("MaterialExpressionComponentMask", {"R": c == 0, "G": c == 1, "B": c == 2, "A": c == 3},
                               {"Input": out}), "", 1)
        if list(comps) == sorted(set(comps)):
            return Out(self.mk("MaterialExpressionComponentMask", {k: (i in comps) for i, k in enumerate("RGBA")},
                               {"Input": out}), "", len(comps))
        parts = []
        run = [comps[0]]
        for c in comps[1:]:
            if c > run[-1]:
                run.append(c)
            else:
                parts.append(run)
                run = [c]
        parts.append(run)
        return self.append_all([self.swizzle(out, tuple(p)) for p in parts])

    def append_all(self, parts, depth=0):
        acc = parts[0]
        for p in parts[1:]:
            m = None if (p == acc or depth > 6) else self.try_merge(acc, p, depth + 1)
            acc = m if m is not None else Out(self.mk("MaterialExpressionAppendVector", {}, {"A": acc, "B": p}), "", acc.width + p.width)
        return acc

    # --- re-vectorisation ---------------------------------------------------
    MERGEABLE = {"Add", "Subtract", "Multiply", "Divide", "Min", "Max", "LinearInterpolate", "OneMinus", "Saturate",
                 "Abs", "Frac", "Floor", "Ceil", "Round", "Truncate", "SquareRoot", "Power", "Sine", "Cosine", "Logarithm2"}

    def lanes_of(self, o):
        n = o.node
        if n.cls == "MaterialExpressionComponentMask":
            src = n.inputs["Input"]
            return src, tuple(i for i, k in enumerate("RGBA") if n.props.get(k))
        if n.cls in MULTI_OUT and o.name in MULTI_OUT[n.cls]:
            return Out(n, "RGBA", 4), MULTI_OUT[n.cls][o.name]
        return None

    def try_merge(self, a, b, depth=0):
        if depth > 12 or a.width + b.width > 4:
            return None
        ca, cb = a.node.cls, b.node.cls
        if ca == cb and ca in ("MaterialExpressionConstant", "MaterialExpressionConstant2Vector",
                               "MaterialExpressionConstant3Vector"):
            return self.const(const_values(a) + const_values(b))
        if ca.startswith("MaterialExpressionConstant") and cb.startswith("MaterialExpressionConstant") \
                and "Vector" not in ca + cb.replace("2Vector", "").replace("3Vector", "") or False:
            pass
        la, lb = self.lanes_of(a), self.lanes_of(b)
        if la and lb and la[0].node is lb[0].node and la[0].name == lb[0].name:
            src, comps = la[0], la[1] + lb[1]
            inc = list(comps) == sorted(set(comps))
            if src.node.cls in MULTI_OUT:
                table = MULTI_OUT[src.node.cls]
                for name, cc in table.items():
                    if cc == comps:
                        return Out(src.node, name, len(comps))
                if "RGBA" in table and inc:
                    full = Out(src.node, "RGBA", 4)
                    return Out(self.mk("MaterialExpressionComponentMask", {k: (i in comps) for i, k in enumerate("RGBA")},
                                       {"Input": full}), "", len(comps))
                return None
            if inc:
                if comps == tuple(range(src.width)):
                    return src
                return Out(self.mk("MaterialExpressionComponentMask", {k: (i in comps) for i, k in enumerate("RGBA")},
                                   {"Input": src}), "", len(comps))
            return None
        if ca != cb or ca[18:] not in self.MERGEABLE or a.node.props != b.node.props:
            return None
        if set(a.node.inputs) != set(b.node.inputs):
            return None
        ins = {}
        for pin in a.node.inputs:
            ia, ib = a.node.inputs[pin], b.node.inputs[pin]
            if ia == ib and ia.width == 1 and (a.width > 1 or b.width > 1 or True):
                if a.width == 1 and b.width == 1:
                    ins[pin] = ia if ia.width == 1 else None
                    # same scalar feeds both lanes -> stays a broadcast scalar
                    ins[pin] = ia
                    continue
            ga = ia if ia.width == a.width else (self.append_all([ia] * a.width, 99) if ia.width == 1 else None)
            gb = ib if ib.width == b.width else (self.append_all([ib] * b.width, 99) if ib.width == 1 else None)
            if ga is None or gb is None:
                return None
            if ga == gb and ga.width == 1:
                ins[pin] = ga
                continue
            m = None if ga == gb else self.try_merge(ga, gb, depth + 1)
            ins[pin] = m if m is not None else Out(self.mk("MaterialExpressionAppendVector", {}, {"A": ga, "B": gb}), "", ga.width + gb.width)
        n = self.mk(a.node.cls, dict(a.node.props), ins)
        return Out(n, "", a.width + b.width)

    def full(self, out):
        """Make sure an Out carries all of its components as one value."""
        if out.name in ("RGBA", "_FULL") and out.node.cls in MULTI_OUT:
            return self.swizzle(out, tuple(range(out.width)))
        return out


# ---------------------------------------------------------------------------
class Emitter:
    def __init__(self, builder, g, vals, env, info, quantities, param_meta, extra_quantities=None):
        self.b = builder
        self.g = g
        self.vals = vals
        self.env = env
        self.info = info
        self.q = dict(quantities)
        if extra_quantities:
            self.q.update(extra_quantities)
        self.meta = param_meta
        self.memo = {}
        self.unpack = {}
        self.normal_tex = set()
        self.engine_inputs = []
        self._qkeys = [(k, v) for k, v in self.q.items() if not k.startswith("_")]
        self.tc_reg = info.find_input("TEXCOORD", 0)
        self.raw_used = set()
        self.not_normal = set()
        self._prep_unpack()
        self.normal_tex -= self.not_normal

    # ------------------------------------------------------------ numerics
    def fv(self, ref):
        if ref.node.id not in self.vals:
            from .evaluate import eval_graph
            self.vals.update(eval_graph(self.g, self.env, needed=[ref]))
        return ffrom(ref_val(self.vals, ref)).astype(np.float64)

    @staticmethod
    def close(a, b, tol=2e-4):
        if a.shape != b.shape:
            return False
        with np.errstate(all="ignore"):
            return bool(np.all(np.abs(a - b) <= tol * np.maximum(1.0, np.abs(b))))

    def _prep_unpack(self):
        for n in self.g.nodes:
            if n.op == "sample" and n.a("mtex") and n.a("mtex")[0] == "2d":
                s = ffrom(self.vals[n.id]).astype(np.float64)
                xy = s[:, :2] * 2 - 1
                z = np.sqrt(np.clip(1 - np.sum(xy * xy, axis=1, keepdims=True), 0, 1))
                self.unpack[n.id] = np.concatenate([xy, z], axis=1)
        # usage scan: which material textures are unpacked as normal maps?
        if self.unpack:
            for n in self.g.nodes:
                if n.op in ("const", "mvec", "mscal", "in", "cb", "sample") or n.width > 3:
                    continue
                if n.id not in self.vals:
                    continue
                v = ffrom(self.vals[n.id]).astype(np.float64)
                for nid, up in self.unpack.items():
                    if nid in self.normal_tex:
                        continue
                    for c in range(n.width):
                        if self.close(v[:, c:c + 1], up[:, 0:1], 1e-4) or self.close(v[:, c:c + 1], up[:, 1:2], 1e-4):
                            self.normal_tex.add(nid)
                            break

    def recognize(self, ref):
        n = ref.node
        if n.op == "cb" and ref.width == 1:
            key = (n.a("ub"), n.a("index"), ref.comps[0])
            b = self.b
            if key == ("View", 136, 2):
                return Out(b.mk("MaterialExpressionTime"), "", 1)
            if key == ("View", 136, 3):
                return Out(b.mk("MaterialExpressionTime", {"bIgnorePause": True}), "", 1)
            if key == ("View", 137, 0):
                return Out(b.mk("MaterialExpressionDeltaTime"), "", 1)
        if n.op == "cb" and n.a("ub") == "View" and n.a("index") == 63 and ref.comps == (0, 1, 2):
            return self.engine_leaf("CameraPositionWS")
        if n.op in ("const", "mvec", "mscal", "in", "cb", "sample", "append"):
            return None
        try:
            v = self.fv(ref)
        except Exception:
            return None
        w = ref.width
        for nid, up in self.unpack.items():
            if nid in self.not_normal:
                continue
            for comps in ((0, 1, 2), (0, 1), (0,), (1,), (2,)):
                if len(comps) == w and self.close(v, up[:, list(comps)], 1e-3):
                    self.normal_tex.add(nid)
                    tex = self.emit_node(self.g.nodes[nid])
                    return self.b.swizzle(tex, comps)
        import itertools
        for name, qv in self._qkeys:
            qw = qv.shape[1]
            if w == qw and self.close(v, qv, 1e-4):
                return self.engine_leaf(name)
            if w < qw:
                for comps in itertools.permutations(range(qw), w):
                    if self.close(v, qv[:, list(comps)], 1e-4):
                        return self.b.swizzle(self.engine_leaf(name), comps)
        return None

    def engine_leaf(self, name):
        b = self.b
        if name == "WorldPosition":
            return Out(b.mk("MaterialExpressionWorldPosition"), "", 3)
        if name == "CameraVectorWS":
            return Out(b.mk("MaterialExpressionCameraVectorWS"), "", 3)
        if name == "CameraPositionWS":
            return Out(b.mk("MaterialExpressionCameraPositionWS"), "", 3)
        if name == "TranslatedWorldPosition":
            return b.op2("MaterialExpressionSubtract", self.engine_leaf("WorldPosition"), self.engine_leaf("CameraPositionWS"), 3)
        if name == "VertexNormalWS":
            return Out(b.mk("MaterialExpressionVertexNormalWS"), "", 3)
        if name == "PixelNormalWS":
            return Out(b.mk("MaterialExpressionPixelNormalWS"), "", 3)
        if name == "TwoSidedSign":
            return Out(b.mk("MaterialExpressionTwoSidedSign"), "", 1)
        if name == "VertexTangentWS":
            return Out(b.mk("MaterialExpressionTransform",
                            {"TransformSourceType": "TRANSFORMSOURCE_Tangent", "TransformType": "TRANSFORM_World"},
                            {"Input": b.const([1.0, 0.0, 0.0])}), "", 3)
        if name == "VertexBinormalWS":
            return Out(b.mk("MaterialExpressionTransform",
                            {"TransformSourceType": "TRANSFORMSOURCE_Tangent", "TransformType": "TRANSFORM_World"},
                            {"Input": b.const([0.0, 1.0, 0.0])}), "", 3)
        return self.placeholder("ENGINE_" + name, 3)

    def placeholder(self, name, width, value=None):
        self.engine_inputs.append(name)
        if width == 1:
            n = self.b.mk("MaterialExpressionScalarParameter", {"ParameterName": name, "DefaultValue": value or 0.0,
                                                                "Group": "_Unresolved engine inputs"})
            n.meta["placeholder"] = True
            return Out(n, "", 1)
        n = self.b.mk("MaterialExpressionVectorParameter", {"ParameterName": name,
                                                            "DefaultValue": {"R": 0.0, "G": 0.0, "B": 0.0, "A": 0.0},
                                                            "Group": "_Unresolved engine inputs"})
        n.meta["placeholder"] = True
        return Out(n, "RGBA", 4)

    # ------------------------------------------------------------ emission
    def emit(self, ref, broadcast=True):
        ref = self._through_append(ref)
        if isinstance(ref, list):
            parts = [self.emit(r, broadcast=False) for r in ref]
            return self.b.append_all(parts)
        if broadcast and ref.width > 1 and len(set(ref.comps)) == 1:
            return self.emit(Ref(ref.node, ref.comps[:1]))
        rec = self.recognize(ref)
        if rec is not None:
            return rec
        if ref.node.op in ELEMENTWISE and len(set(ref.comps)) < ref.node.width:
            sl = self.slice(ref)
            if sl is not None:
                return self.emit(sl, broadcast)
        if ref.node.op == "sample":
            self.raw_used.add(ref.node.id)
        full = self.emit_node(ref.node)
        return self.b.swizzle(full, ref.comps)

    def slice(self, ref):
        """Re-express selected lanes of an element-wise op as a narrower op node."""
        n = ref.node
        uniq = []
        for c in ref.comps:
            if c not in uniq:
                uniq.append(c)
        args = [Ref(a.node, [a.comps[c] for c in uniq]) for a in n.args]
        nn = self.g.node(n.op, args, len(uniq), n.attrs)
        nn.tag = n.tag
        if nn.id not in self.vals:
            from .evaluate import eval_graph
            self.vals.update(eval_graph(self.g, self.env, needed=[nn.ref()]))
        return Ref(nn, [uniq.index(c) for c in ref.comps])

    def _through_append(self, ref):
        n = ref.node
        if n.op != "append":
            return ref
        flat = []
        for a in n.args:
            for c in a.comps:
                flat.append(Ref(a.node, (c,)))
        sel = [flat[c] for c in ref.comps]
        if all(s.node is sel[0].node for s in sel):
            return self._through_append(Ref(sel[0].node, [s.comps[0] for s in sel]))
        groups = []
        for s in sel:
            if groups and groups[-1][0] is s.node:
                groups[-1][1].append(s.comps[0])
            else:
                groups.append([s.node, [s.comps[0]]])
        return [self._through_append(Ref(nn, cc)) for nn, cc in groups]

    def emit_node(self, n):
        out = self.memo.get(n.id)
        if out is not None:
            return out
        out = self._emit_node(n)
        if isinstance(out, Out) and out.node.ir is None:
            out.node.ir = n
        self.memo[n.id] = out
        return out

    def _arg(self, a):
        return self.emit(a)

    def _same(self, a, b):
        return a.node is b.node and a.comps == b.comps

    def _emit_node(self, n):
        g = self.g
        b = self.b
        op = n.op
        if op == "const":
            return b.const(g.const_vals(n.ref()))
        if op == "mvec":
            e = self.info.es.vectors[n.a("i")]
            o = self.emit_uexpr(e)
            return self._pad(o, 4)
        if op == "mscal":
            return self.emit_uexpr(self.info.es.scalars[n.a("j")])
        if op == "in":
            return self.emit_input(n)
        if op == "cb":
            return self.emit_engine_cb(n)
        if op == "sample":
            return self.emit_sample(n)
        if op in ("opaque", "load", "cb_dyn"):
            return self.placeholder("UNSUPPORTED_%s_%d" % (op, n.id), 4 if n.width > 1 else 1)

        # ---- patterns
        if op == "add" and n.width == 3:
            tr = self._tbn_transform(n)
            if tr is not None:
                return tr
        if op == "add":
            a, c = n.args
            for x, y in ((a, c), (c, a)):
                # Lerp: t*(B - A) + A
                if y.node.op != "const" and x.node.op == "mul":
                    m1, m2 = x.node.args
                    for t, d in ((m1, m2), (m2, m1)):
                        dd = self._sub_ref(d, x.comps)
                        if dd.node.op == "add":
                            p, q = dd.node.args
                            for bb, na in ((p, q), (q, p)):
                                if na.node.op == "neg":
                                    inner = self._sub_ref(na.node.args[0], na.comps)
                                    inner = self._sub_ref(inner, dd.comps) if False else Ref(na.node.args[0].node, [na.node.args[0].comps[k] for k in [na.comps[j] for j in dd.comps]])
                                    if self._same(inner, y):
                                        tt = self._sub_ref(t, x.comps)
                                        bv = Ref(bb.node, [bb.comps[k] for k in dd.comps])
                                        return Out(b.mk("MaterialExpressionLinearInterpolate", {},
                                                        {"A": self.emit(y), "B": self.emit(bv), "Alpha": self.emit(tt)}), "", n.width)
            for x, y in ((a, c), (c, a)):
                if y.node.op == "neg":
                    inner = Ref(y.node.args[0].node, [y.node.args[0].comps[k] for k in y.comps])
                    if g.is_const(x, 1.0):
                        return b.op1("MaterialExpressionOneMinus", self.emit(inner), width=n.width)
                    return b.op2("MaterialExpressionSubtract", self.emit(x), self.emit(inner), n.width)
            return b.op2("MaterialExpressionAdd", self.emit(a), self.emit(c), n.width)
        if op == "mul":
            a, c = n.args
            for x, y in ((a, c), (c, a)):
                # normalize: x * rsq(dot(x, x))
                if y.node.op == "rsq" and len(set(y.comps)) == 1:
                    dn = y.node.args[0].node
                    if dn.op == "dot" and self._same(dn.args[0], dn.args[1]) and self._same(dn.args[0], x):
                        return b.op1("MaterialExpressionNormalize", self.emit(x), width=n.width)
            if g.is_const(c, -1.0):
                return b.op2("MaterialExpressionMultiply", self.emit(a), b.const([-1.0]), n.width)
            return b.op2("MaterialExpressionMultiply", self.emit(a), self.emit(c), n.width)
        if op == "exp2":
            x = n.args[0]
            if x.node.op == "mul":
                p, q = x.node.args
                for l, e in ((p, q), (q, p)):
                    lr = self._sub_ref(l, x.comps)
                    if lr.node.op == "log2":
                        base = Ref(lr.node.args[0].node, [lr.node.args[0].comps[k] for k in lr.comps])
                        if base.node.op == "abs":
                            base = Ref(base.node.args[0].node, [base.node.args[0].comps[k] for k in base.comps])
                        elif base.node.op == "max":
                            m1, m2 = base.node.args
                            for u, v in ((m1, m2), (m2, m1)):
                                if g.is_const(v, 0.0):
                                    base = Ref(u.node, [u.comps[k] for k in base.comps])
                                    break
                        er = self._sub_ref(e, x.comps)
                        return Out(b.mk("MaterialExpressionPower", {}, {"Base": self.emit(base), "Exponent": self.emit(er)}), "", n.width)
            return Out(b.mk("MaterialExpressionPower", {}, {"Base": b.const([2.0]), "Exponent": self.emit(x)}), "", n.width)
        if op == "neg":
            return b.op2("MaterialExpressionMultiply", self.emit(n.args[0]), b.const([-1.0]), n.width)
        simple1 = {"abs": "MaterialExpressionAbs", "sat": "MaterialExpressionSaturate", "sqrt": "MaterialExpressionSquareRoot",
                   "frc": "MaterialExpressionFrac", "floor": "MaterialExpressionFloor", "ceil": "MaterialExpressionCeil",
                   "round": "MaterialExpressionRound", "trunc": "MaterialExpressionTruncate",
                   "ddx": "MaterialExpressionDDX", "ddy": "MaterialExpressionDDY",
                   "log2": "MaterialExpressionLogarithm2"}
        if op in simple1:
            return b.op1(simple1[op], self.emit(n.args[0]), width=n.width)
        if op in ("sin", "cos"):
            cls = "MaterialExpressionSine" if op == "sin" else "MaterialExpressionCosine"
            return b.op1(cls, self.emit(n.args[0]), {"Period": 2 * math.pi}, width=n.width)
        if op == "rsq":
            return b.op2("MaterialExpressionDivide", b.const([1.0]), b.op1("MaterialExpressionSquareRoot", self.emit(n.args[0])), n.width)
        if op == "rcp":
            return b.op2("MaterialExpressionDivide", b.const([1.0]), self.emit(n.args[0]), n.width)
        if op in ("add", "mul", "div", "min", "max"):
            pass
        if op == "div":
            return b.op2("MaterialExpressionDivide", self.emit(n.args[0]), self.emit(n.args[1]), n.width)
        if op in ("min", "max"):
            return b.op2("MaterialExpressionMin" if op == "min" else "MaterialExpressionMax",
                         self.emit(n.args[0]), self.emit(n.args[1]), n.width)
        if op == "dot":
            a, c = n.args
            return Out(b.mk("MaterialExpressionDotProduct", {}, {"A": self.emit(a, False), "B": self.emit(c, False)}), "", 1)
        if op == "select":
            m, t, f = n.args
            mn = m.node
            if n.width == 1 and mn.op == "cmp" and mn.a("op") in ("lt", "ge", "eq", "ne"):
                ca = Ref(mn.args[0].node, [mn.args[0].comps[k] for k in m.comps])
                cb = Ref(mn.args[1].node, [mn.args[1].comps[k] for k in m.comps])
                T, Fv = self.emit(t), self.emit(f)
                pins = {"lt": (Fv, Fv, T), "ge": (T, T, Fv), "eq": (Fv, T, Fv), "ne": (T, Fv, T)}[mn.a("op")]
                return Out(b.mk("MaterialExpressionIf", {"EqualsThreshold": 0.0},
                                {"A": self.emit(ca), "B": self.emit(cb), "AGreaterThanB": pins[0],
                                 "AEqualsB": pins[1], "ALessThanB": pins[2]}), "", max(T.width, Fv.width))
            return self.custom(n)
        return self.custom(n)

    def _tbn_transform(self, n):
        """a*T + b*B + c*N  ->  Transform(float3(a,b,c), Tangent -> World)."""
        tbn = self.q.get("_TBN")
        if tbn is None:
            return None
        bases = list(tbn)
        s_ = self.q.get("TwoSidedSign")
        if s_ is not None:
            bases += [v * s_ for v in tbn]

        def terms(ref, out):
            if ref.node.op == "add" and ref.comps == tuple(range(ref.node.width)) and ref.node.width == 3:
                for a in ref.node.args:
                    terms(a, out)
            else:
                out.append(ref)
            return out

        coef = [None, None, None]
        for t in terms(n.ref(), []):
            if t.node.op != "mul":
                return None
            a, c = t.node.args
            hit = False
            for x, y in ((a, c), (c, a)):
                xr = Ref(x.node, [x.comps[k] for k in t.comps])
                yc = [y.comps[k] for k in t.comps]
                if len(set(yc)) != 1:
                    continue
                try:
                    xv = self.fv(xr)
                except Exception:
                    continue
                for i, bv in enumerate(bases):
                    if self.close(xv, bv, 1e-4) and coef[i % 3] is None:
                        coef[i % 3] = Ref(y.node, (yc[0],))
                        hit = True
                        break
                if hit:
                    break
            if not hit:
                return None
        if sum(c is not None for c in coef) < 2:
            return None
        parts = [self.emit(c) if c is not None else self.b.const([0.0]) for c in coef]
        vec = self.b.append_all(parts)
        node = self.b.mk("MaterialExpressionTransform",
                         {"TransformSourceType": "TRANSFORMSOURCE_Tangent", "TransformType": "TRANSFORM_World"},
                         {"Input": vec})
        return Out(node, "", 3)

    def _sub_ref(self, r, comps):
        return Ref(r.node, [r.comps[k] for k in comps])

    def _pad(self, out, w):
        return out if out.width >= w else Out(out.node, out.name, out.width)

    # ------------------------------------------------------------ custom HLSL
    def custom(self, n):
        """Fallback: a Custom node implementing one IR op exactly."""
        from .match import material_dependent
        if not material_dependent(n.ref(), {}):
            return self.engine_custom(n)
        return self.custom_with_inputs(n)

    def engine_custom(self, n):
        """Engine-only logic (dither, frame index ...) as ONE Custom node without inputs."""
        code = hlsl_for(n, self.info)
        if code is None:
            return self.custom_with_inputs(n)
        node = self.b.mk("MaterialExpressionCustom", {"Code": code, "OutputType": "CMOT_Float%d" % n.width,
                                                      "Description": "Engine logic (lifted)", "Inputs": []})
        node.ir = n
        node.meta["engine_ir"] = n
        return Out(node, "", n.width)

    def custom_with_inputs(self, n):
        names = "ABCDEFGH"
        ins = {}
        arg_types = []
        for i, a in enumerate(n.args):
            o = self.emit(a, False)
            ins[names[i]] = o
            arg_types.append(o.width)
        code = custom_code(n, names[:len(n.args)])
        w = n.width
        node = self.b.mk("MaterialExpressionCustom", {"Code": code, "OutputType": "CMOT_Float%d" % w,
                                                      "Description": "Lifted %s" % n.op,
                                                      "Inputs": list(names[:len(n.args)])}, ins)
        node.ir = n
        node.meta["custom_ir"] = n
        return Out(node, "", w)

    # ------------------------------------------------------------ leaves
    def emit_engine_cb(self, n):
        from .ue import cb_member_code, VIEW_FIELDS
        ub, idx = n.a("ub"), n.a("index")
        code = cb_member_code(ub, idx)
        if code is None:
            return self.placeholder("ENGINE_%s[%d]" % (ub, idx), 4)
        node = self.b.mk("MaterialExpressionCustom", {"Code": "return %s;" % code, "OutputType": "CMOT_Float4",
                                                      "Description": "%s[%d]" % (ub, idx), "Inputs": []})
        node.meta["engine_cb"] = (ub, idx)
        node.ir = n
        return Out(node, "", 4)

    def emit_input(self, n):
        reg = n.a("reg")
        sem = self.info.input_semantic(reg)
        b = self.b
        if sem and sem[0][0] == "TEXCOORD" and sem[0][1] < 8 and len(sem) == 1:
            idx = sem[0][1]
            o = Out(b.mk("MaterialExpressionTextureCoordinate", {"CoordinateIndex": idx * 2 if False else idx}), "", 2)
            return Out(o.node, "", 2)
        if sem and sem[0][0] == "TEXCOORD" and sem[0][1] == 11:
            vn = self.engine_leaf("VertexNormalWS")
            return b.append_all([vn, self.placeholder("ENGINE_TangentSign", 1)])
        if sem and sem[0][0] == "TEXCOORD" and sem[0][1] == 10:
            return b.append_all([self.engine_leaf("VertexTangentWS"), b.const([0.0])])
        if sem and sem[0][0] == "COLOR":
            return Out(b.mk("MaterialExpressionVertexColor"), "_FULL", 4)
        if sem and sem[0][0] == "SV_POSITION":
            n2 = b.mk("MaterialExpressionCustom", {"Code": "return Parameters.SvPosition;", "OutputType": "CMOT_Float4",
                                                   "Description": "SV_Position", "Inputs": []})
            n2.meta["svpos_reg"] = reg
            return Out(n2, "", 4)
        return self.placeholder("ENGINE_input_%s" % (sem[0][0] + str(sem[0][1]) if sem else reg), 4)

    def emit_sample(self, n):
        b = self.b
        kind, i = n.a("mtex") if n.a("mtex") else (None, None)
        if kind is None:
            return self.placeholder("ENGINE_texture_t%d" % n.a("slot"), 4)
        e = self.info.texture_expr(kind, i)
        cls = {"2d": "MaterialExpressionTextureSampleParameter2D", "cube": "MaterialExpressionTextureSampleParameterCube",
               "volume": "MaterialExpressionTextureSampleParameterVolume"}[kind]
        name = getattr(e, "Name", None)
        meta = self.meta.get(name, {}) if name else {}
        if name:
            props = {"ParameterName": name}
        else:
            cls = "MaterialExpressionTextureSample"
            props = {"TextureIndexHint": e.TextureIndex, "IsCube": kind == "cube"}
        if meta.get("Texture"):
            props["Texture"] = meta["Texture"]
        if meta.get("Group") and name:
            props["Group"] = meta["Group"]
        stype = meta.get("SamplerType")
        if n.id in self.normal_tex:
            stype = "SAMPLERTYPE_Normal"
        else:
            if stype == "SAMPLERTYPE_Normal" or not stype:
                stype = guess_sampler_type(name or "", meta.get("Texture"))
            if stype == "SAMPLERTYPE_Normal":
                # sampled raw in the shader, so it cannot be a Normal sampler
                stype = "SAMPLERTYPE_LinearColor"
        props["SamplerType"] = stype
        if e.__dict__.get("SamplerSource") not in (None, 0):
            props["SamplerSource"] = {1: "SSM_Wrap_WorldGroupSettings", 2: "SSM_Clamp_WorldGroupSettings"}.get(e.SamplerSource, "SSM_FromTextureAsset")
        inputs = {}
        coord = n.args[0]
        if not (self.tc_reg is not None and coord.node.op == "in" and coord.node.a("reg") == self.tc_reg and coord.comps == (0, 1)):
            inputs["Coordinates"] = self.emit(coord, False)
        sop = n.a("op")
        if sop == "SAMPLE_L" and len(n.args) > 1:
            props["MipValueMode"] = "TMVM_MipLevel"
            inputs["MipValue"] = self.emit(n.args[1])
        elif sop == "SAMPLE_B" and len(n.args) > 1:
            props["MipValueMode"] = "TMVM_MipBias"
            inputs["MipValue"] = self.emit(n.args[1])
        elif sop == "SAMPLE_D" and len(n.args) > 2:
            props["MipValueMode"] = "TMVM_Derivative"
            inputs["CoordinatesDX"] = self.emit(n.args[1], False)
            inputs["CoordinatesDY"] = self.emit(n.args[2], False)
        node = b.mk(cls, props, inputs)
        node.meta["tex_key"] = ("mtex", kind, i)
        node.meta["normal"] = stype == "SAMPLERTYPE_Normal"
        return Out(node, "RGBA", 4)

    def _looks_normal(self, n):
        return False

    # ------------------------------------------------------------ uniform expressions
    def emit_uexpr(self, e):
        b = self.b
        k = e.kind
        d = e.__dict__
        if k == "Constant":
            v = d["Value"]
            w = uexpr_width(e)
            return b.const([v["R"], v["G"], v["B"], v["A"]][:w])
        if k == "VectorParameter":
            meta = self.meta.get(d["Name"], {})
            props = {"ParameterName": d["Name"], "DefaultValue": meta.get("Default", d["DefaultValue"])}
            if meta.get("Group"):
                props["Group"] = meta["Group"]
            return Out(b.mk("MaterialExpressionVectorParameter", props), "RGBA", 4)
        if k == "ScalarParameter":
            meta = self.meta.get(d["Name"], {})
            props = {"ParameterName": d["Name"], "DefaultValue": meta.get("Default", d["DefaultValue"])}
            if meta.get("Group"):
                props["Group"] = meta["Group"]
            if meta.get("Range"):
                props["SliderMin"], props["SliderMax"] = meta["Range"]
            return Out(b.mk("MaterialExpressionScalarParameter", props), "", 1)
        if k == "ComponentSwizzle":
            x = self.emit_uexpr(d["X"])
            idx = [d["IndexR"], d["IndexG"], d["IndexB"], d["IndexA"]][:d["NumElements"]]
            return b.swizzle(x, tuple(max(i, 0) for i in idx))
        if k == "FoldedMath":
            A, B = self.emit_uexpr(d["A"]), self.emit_uexpr(d["B"])
            A, B = b.full(A), b.full(B)
            op = d["Op"]
            if op == 1 and A.node.cls == "MaterialExpressionConstant" and A.node.props.get("R") == 1.0:
                return b.op1("MaterialExpressionOneMinus", B)
            cls = {0: "MaterialExpressionAdd", 1: "MaterialExpressionSubtract", 2: "MaterialExpressionMultiply",
                   3: "MaterialExpressionDivide", 4: "MaterialExpressionDotProduct"}[op]
            return b.op2(cls, A, B, 1 if op == 4 else max(A.width, B.width))
        if k == "AppendVector":
            A = b.full(self.emit_uexpr(d["A"]))
            B = b.full(self.emit_uexpr(d["B"]))
            return Out(b.mk("MaterialExpressionAppendVector", {}, {"A": A, "B": B}), "", min(4, A.width + B.width))
        if k in ("Max", "Min"):
            return b.op2("MaterialExpression" + k, b.full(self.emit_uexpr(d["A"])), b.full(self.emit_uexpr(d["B"])))
        if k == "Clamp":
            n = b.mk("MaterialExpressionClamp", {}, {"Input": b.full(self.emit_uexpr(d["Input"])),
                                                     "Min": b.full(self.emit_uexpr(d["Min"])),
                                                     "Max": b.full(self.emit_uexpr(d["Max"]))})
            return Out(n, "", uexpr_width(e))
        one = {"Saturate": "Saturate", "Floor": "Floor", "Ceil": "Ceil", "Frac": "Frac", "Abs": "Abs",
               "Round": "Round", "Truncate": "Truncate", "Sign": "Sign", "SquareRoot": "SquareRoot",
               "Logarithm2": "Logarithm2", "Logarithm10": "Logarithm10", "Periodic": "Frac"}
        if k in one:
            return b.op1("MaterialExpression" + one[k], b.full(self.emit_uexpr(d["X"])))
        if k == "Sine":
            return b.op1("MaterialExpressionCosine" if d.get("bIsCosine") else "MaterialExpressionSine",
                         b.full(self.emit_uexpr(d["X"])), {"Period": 2 * math.pi})
        if k in ("Time", "RealTime"):
            return Out(b.mk("MaterialExpressionTime", {"bIgnorePause": k == "RealTime"}), "", 1)
        if k == "DeltaTime":
            return Out(b.mk("MaterialExpressionDeltaTime"), "", 1)
        return self.placeholder("UNSUPPORTED_uniform_%s" % k, uexpr_width(e))


def guess_sampler_type(name, texture):
    s = (name + " " + (texture or "")).lower()
    tex = (texture or "").rsplit("/", 1)[-1].lower()
    if re.search(r"(_n|_nrm|_normal)(\.|$|_)", tex) or "normal" in name.lower():
        return "SAMPLERTYPE_Normal"
    if re.search(r"_(bc|d|diff|diffuse|albedo|col|color|basecolor)(\.|$|_)", tex):
        return "SAMPLERTYPE_Color"
    if re.search(r"_(m|r|ao|orm|mask|masks|rough|spec|h|height|opacity|op|a|alpha|pdo|id|strand|flow)(\.|$|_)", tex):
        return "SAMPLERTYPE_Masks"
    if any(w in s for w in ("mask", "rough", "ao", "height", "strand", "flow", "pdo", "spec", "opacity")):
        return "SAMPLERTYPE_Masks"
    return "SAMPLERTYPE_Color"


CMP_SYM = {"lt": "<", "ge": ">=", "eq": "==", "ne": "!=", "ilt": "<", "ige": ">=", "ieq": "==", "ine": "!=",
           "ult": "<", "uge": ">="}


def custom_code(n, names):
    """HLSL body for a Custom node that reproduces one IR op exactly."""
    op = n.op
    A = names[0] if names else None
    if op == "select":
        return "return (asuint(%s) != 0) ? %s : %s;" % tuple(names[:3])
    if op == "cmp":
        o = n.a("op")
        cast = "asint" if o.startswith("i") else ("asuint" if o.startswith("u") else "")
        return "return asfloat((%s(%s) %s %s(%s)) ? 0xffffffffu : 0u);" % (cast, names[0], CMP_SYM[o], cast, names[1])
    tmpl = {
        "and": "return asfloat(asuint(A) & asuint(B));", "or": "return asfloat(asuint(A) | asuint(B));",
        "xor": "return asfloat(asuint(A) ^ asuint(B));", "not": "return asfloat(~asuint(A));",
        "iadd": "return asfloat(asint(A) + asint(B));", "imul": "return asfloat(asint(A) * asint(B));",
        "ishl": "return asfloat(asint(A) << (asuint(B) & 31));", "ishr": "return asfloat(asint(A) >> (asuint(B) & 31));",
        "ushr": "return asfloat(asuint(A) >> (asuint(B) & 31));", "ineg": "return asfloat(-asint(A));",
        "imax": "return asfloat(max(asint(A), asint(B)));", "imin": "return asfloat(min(asint(A), asint(B)));",
        "umax": "return asfloat(max(asuint(A), asuint(B)));", "umin": "return asfloat(min(asuint(A), asuint(B)));",
        "udiv": "return asfloat(asuint(A) / asuint(B));", "urem": "return asfloat(asuint(A) % asuint(B));",
        "itof": "return (float)asint(A);", "utof": "return (float)asuint(A);",
        "ftoi": "return asfloat((int)A);", "ftou": "return asfloat((uint)A);",
        "imad": "return asfloat(asint(A) * asint(B) + asint(C));", "umad": "return asfloat(asuint(A) * asuint(B) + asuint(C));",
        "f16tof32": "return f16tof32(asuint(A));", "f32tof16": "return asfloat(f32tof16(A));",
        "countbits": "return asfloat(countbits(asuint(A)));", "iabs": "return asfloat(abs(asint(A)));",
        "add": "return A + B;", "mul": "return A * B;", "div": "return A / B;", "min": "return min(A, B);",
        "max": "return max(A, B);", "dot": "return dot(A, B);", "append": "return float4(A, B);",
    }
    t = tmpl.get(op)
    if t:
        for i, nm in enumerate("ABCDEFGH"):
            if i < len(names):
                t = re.sub(r"\b%s\b" % nm, names[i], t)
        return t
    return "return %s(%s);" % (op, ", ".join(names))


# ---------------------------------------------------------------------------
# HLSL code generation for engine-only IR cones (zero-input Custom nodes)
_FN1 = {"abs": "abs", "sat": "saturate", "sqrt": "sqrt", "rsq": "rsqrt", "exp2": "exp2", "log2": "log2",
        "frc": "frac", "floor": "floor", "ceil": "ceil", "round": "round", "trunc": "trunc", "sin": "sin",
        "cos": "cos", "ddx": "ddx", "ddy": "ddy"}
_INT2 = {"and": ("&", "asuint"), "or": ("|", "asuint"), "xor": ("^", "asuint"), "iadd": ("+", "asint"),
         "imul": ("*", "asint"), "ishl": ("<<", "asint"), "ishr": (">>", "asint"), "ushr": (">>", "asuint"),
         "udiv": ("/", "asuint"), "urem": ("%", "asuint")}


def hlsl_for(root, info):
    from .ue import cb_member_code
    lines = []
    names = {}

    def ty(w):
        return "float" if w == 1 else "float%d" % w

    def ref(r):
        v = visit(r.node)
        if v is None:
            raise ValueError
        w = r.node.width
        if w == 1 and len(r.comps) == 1:
            return v
        if w == 1:
            return "%s.%s" % (v, "x" * len(r.comps)) if False else "((%s)%s)" % (ty(len(r.comps)), v)
        return "%s.%s" % (v, "".join("xyzw"[c] for c in r.comps))

    def visit(n):
        if n.id in names:
            return names[n.id]
        op = n.op
        w = n.width
        a = [ref(x) for x in n.args] if op not in ("const",) else []
        if op == "const":
            bits = n.a("bits")
            e = "asfloat(%s(%s))" % ("uint" if w == 1 else "uint%d" % w, ", ".join("0x%08xu" % b for b in bits))
        elif op == "in":
            sem = info.input_semantic(n.a("reg"))
            if sem and sem[0][0] == "SV_POSITION":
                e = "Parameters.SvPosition"
            else:
                return None
        elif op == "cb":
            c = cb_member_code(n.a("ub"), n.a("index"))
            if c is None:
                return None
            e = c
        elif op == "add":
            e = "%s + %s" % (a[0], a[1])
        elif op == "mul":
            e = "%s * %s" % (a[0], a[1])
        elif op == "div":
            e = "%s / %s" % (a[0], a[1])
        elif op in ("min", "max"):
            e = "%s(%s, %s)" % (op, a[0], a[1])
        elif op == "neg":
            e = "-%s" % a[0]
        elif op == "rcp":
            e = "1.0 / %s" % a[0]
        elif op in _FN1:
            e = "%s(%s)" % (_FN1[op], a[0])
        elif op == "dot":
            e = "dot(%s, %s)" % (a[0], a[1])
        elif op == "append":
            e = "%s(%s)" % (ty(w), ", ".join(a))
        elif op == "cmp":
            o = n.a("op")
            cast = "asint" if o.startswith("i") else ("asuint" if o.startswith("u") else "")
            sym = {"lt": "<", "ge": ">=", "eq": "==", "ne": "!=", "ilt": "<", "ige": ">=", "ieq": "==",
                   "ine": "!=", "ult": "<", "uge": ">="}[o]
            it = "int" if w == 1 else "int%d" % w
            e = "asfloat(-(%s)(%s(%s) %s %s(%s)))" % (it, cast, a[0], sym, cast, a[1])
        elif op == "select":
            e = "(asuint(%s) != 0) ? %s : %s" % (a[0], a[1], a[2])
        elif op in _INT2:
            sym, cast = _INT2[op]
            if op in ("ishl", "ishr", "ushr"):
                e = "asfloat(%s(%s) %s (asuint(%s) & 31))" % (cast, a[0], sym, a[1])
            else:
                e = "asfloat(%s(%s) %s %s(%s))" % (cast, a[0], sym, cast, a[1])
        elif op == "not":
            e = "asfloat(~asuint(%s))" % a[0]
        elif op == "ineg":
            e = "asfloat(-asint(%s))" % a[0]
        elif op in ("imax", "imin", "umax", "umin"):
            cast = "asint" if op[0] == "i" else "asuint"
            e = "asfloat(%s(%s(%s), %s(%s)))" % ("max" if "max" in op else "min", cast, a[0], cast, a[1])
        elif op in ("itof", "utof"):
            e = "(%s)%s(%s)" % (ty(w), "asint" if op == "itof" else "asuint", a[0])
        elif op in ("ftoi", "ftou"):
            t = ("int" if op == "ftoi" else "uint") + ("" if w == 1 else str(w))
            e = "asfloat((%s)%s)" % (t, a[0])
        elif op in ("imad", "umad"):
            c = "asint" if op == "imad" else "asuint"
            e = "asfloat(%s(%s) * %s(%s) + %s(%s))" % (c, a[0], c, a[1], c, a[2])
        elif op == "countbits":
            e = "asfloat(countbits(asuint(%s)))" % a[0]
        elif op == "iabs":
            e = "asfloat(abs(asint(%s)))" % a[0]
        else:
            return None
        nm = "t%d" % n.id
        lines.append("%s %s = %s;" % (ty(w), nm, e))
        names[n.id] = nm
        return nm

    try:
        r = visit(root)
    except ValueError:
        return None
    if r is None:
        return None
    return "\n".join(lines + ["return %s;" % r])
