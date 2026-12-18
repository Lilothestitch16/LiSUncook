"""Numeric model of Unreal material expression nodes, used to verify that an
emitted node graph computes the same values as the lifted shader."""
import numpy as np

from .ir import F, U, fbits, ffrom, UNARY, BINARY, CMP, INT_EVAL
from .evaluate import tex_fn
from .emit import MULTI_OUT


class UEEval:
    def __init__(self, env, emitter):
        self.env = env
        self.em = emitter
        self.q = emitter.q
        self.memo = {}
        self.S = env.S

    def out(self, o):
        v = self.node(o.node)
        cls = o.node.cls
        if cls in MULTI_OUT and o.name in MULTI_OUT[cls]:
            return v[:, list(MULTI_OUT[cls][o.name])]
        if o.name in ("RGBA", "_FULL"):
            return v[:, :o.width]
        return v[:, :o.width] if v.shape[1] >= o.width else v

    def inp(self, n, pin, default=None):
        o = n.inputs.get(pin)
        if o is None:
            return default
        return self.out(o)

    def node(self, n):
        if n.idx in self.memo:
            return self.memo[n.idx]
        with np.errstate(all="ignore"):
            v = self._node(n)
            v = np.asarray(v, dtype=np.float32).astype(np.float64)
        if v.ndim == 1:
            v = v[:, None]
        self.memo[n.idx] = v
        return v

    @staticmethod
    def _bc(a, b):
        if a.shape[1] == 1 and b.shape[1] > 1:
            a = np.repeat(a, b.shape[1], axis=1)
        if b.shape[1] == 1 and a.shape[1] > 1:
            b = np.repeat(b, a.shape[1], axis=1)
        return a, b

    def _ir_leaf(self, n):
        ir = n.ir
        if ir is not None and ir.id in self.em.vals:
            return ffrom(self.em.vals[ir.id]).astype(np.float64)
        return np.zeros((self.S, 4))

    def _node(self, n):
        c = n.cls[len("MaterialExpression"):]
        p = n.props
        S = self.S
        if c == "Constant":
            return np.full((S, 1), p["R"])
        if c == "Constant2Vector":
            return np.tile([p["R"], p["G"]], (S, 1))
        if c in ("Constant3Vector", "Constant4Vector"):
            k = p["Constant"]
            v = [k["R"], k["G"], k["B"], k["A"]]
            return np.tile(v[:3] if c == "Constant3Vector" else v, (S, 1))
        if c in ("ScalarParameter", "VectorParameter"):
            if n.meta.get("placeholder"):
                return self._ir_leaf(n)
            v = self.env.params[p["ParameterName"]].astype(np.float64)
            return v[:, :1] if c == "ScalarParameter" else v
        if c.startswith("TextureSampleParameter") or c == "TextureSample":
            co = self.inp(n, "Coordinates")
            if co is None:
                reg = self.em.tc_reg
                co = ffrom(self.env.input(reg))[:, :2].astype(np.float64)
            s = ffrom(tex_fn(n.meta["tex_key"], co.astype(F))).astype(np.float64)
            if n.meta.get("normal"):
                xy = s[:, :2] * 2 - 1
                z = np.sqrt(np.clip(1 - np.sum(xy * xy, 1, keepdims=True), 0, 1))
                s = np.concatenate([xy, z, np.ones((S, 1))], 1)
            return s
        if c == "TextureCoordinate":
            return ffrom(self.env.input(self.em.tc_reg))[:, :2].astype(np.float64)
        if c in ("WorldPosition", "CameraVectorWS", "CameraPositionWS", "VertexNormalWS", "PixelNormalWS", "TwoSidedSign"):
            return self.q[c]
        if c in ("Time", "DeltaTime"):
            info = self.em.info
            idx, comp = (136, 3 if p.get("bIgnorePause") else 2) if c == "Time" else (137, 0)
            return ffrom(self.env.cb(info.view_slot, idx))[:, comp:comp + 1].astype(np.float64)
        if c == "Transform":
            x = self.inp(n, "Input")
            T, B, N = self.q["_TBN"]
            fl = self.q.get("_flipvec")
            if fl is not None:
                T, B, N = fl
            return x[:, 0:1] * T + x[:, 1:2] * B + x[:, 2:3] * N
        if c == "Custom":
            if n.meta.get("engine_cb") is not None or n.meta.get("engine_ir") is not None:
                return self._ir_leaf(n)
            if n.meta.get("svpos_reg") is not None:
                return ffrom(self.env.input(n.meta["svpos_reg"])).astype(np.float64)
            ir = n.meta.get("custom_ir")
            if ir is None:
                return np.zeros((S, 4))
            args = [self.inp(n, nm) for nm in n.props["Inputs"]]
            return ffrom(eval_ir_op(ir, [fbits(a.astype(F)) for a in args])).astype(np.float64)
        with np.errstate(all="ignore"):
            if c in ("Add", "Subtract", "Multiply", "Divide", "Min", "Max"):
                a, b = self._bc(self.inp(n, "A"), self.inp(n, "B"))
                return {"Add": a + b, "Subtract": a - b, "Multiply": a * b, "Divide": a / b,
                        "Min": np.minimum(a, b), "Max": np.maximum(a, b)}[c]
            if c == "LinearInterpolate":
                a, b = self._bc(self.inp(n, "A"), self.inp(n, "B"))
                t = self.inp(n, "Alpha")
                a, t = self._bc(a, t)
                b, t = self._bc(b, t)
                return a + t * (b - a)
            if c == "OneMinus":
                return 1 - self.inp(n, "Input")
            if c == "Power":
                a, b = self._bc(self.inp(n, "Base"), self.inp(n, "Exponent"))
                return np.power(np.abs(a), b)
            if c == "Normalize":
                x = self.inp(n, "Input")
                return x / np.linalg.norm(x, axis=1, keepdims=True)
            if c == "DotProduct":
                a, b = self.inp(n, "A"), self.inp(n, "B")
                return np.sum(a * b, axis=1, keepdims=True)
            if c == "AppendVector":
                return np.concatenate([self.inp(n, "A"), self.inp(n, "B")], 1)
            if c == "ComponentMask":
                x = self.inp(n, "Input")
                idx = [i for i, k in enumerate("RGBA") if p.get(k)]
                return x[:, idx]
            if c == "If":
                a, b = self.inp(n, "A"), self.inp(n, "B")
                gt, eq, lt = self.inp(n, "AGreaterThanB"), self.inp(n, "AEqualsB"), self.inp(n, "ALessThanB")
                w = max(gt.shape[1], eq.shape[1], lt.shape[1])
                gt, eq, lt = (np.repeat(x, w, 1) if x.shape[1] == 1 else x for x in (gt, eq, lt))
                thr = p.get("EqualsThreshold", 1e-5)
                d = (a - b)[:, :1]
                return np.where(np.abs(d) <= thr, eq, np.where(d > 0, gt, lt))
            fn = {"Saturate": lambda x: np.clip(x, 0, 1), "Abs": np.abs, "Frac": lambda x: x - np.floor(x),
                  "Floor": np.floor, "Ceil": np.ceil, "Round": np.round, "Truncate": np.trunc,
                  "SquareRoot": np.sqrt, "Logarithm2": np.log2, "Logarithm10": np.log10, "Sign": np.sign,
                  "DDX": np.zeros_like, "DDY": np.zeros_like}.get(c)
            if fn is not None:
                return fn(self.inp(n, "Input"))
            if c in ("Sine", "Cosine"):
                x = self.inp(n, "Input") * (2 * np.pi / p.get("Period", 1.0))
                return np.sin(x) if c == "Sine" else np.cos(x)
            if c == "Clamp":
                return np.clip(self.inp(n, "Input"), self.inp(n, "Min"), self.inp(n, "Max"))
        raise ValueError("no numeric model for %s" % n.cls)


def eval_ir_op(ir, args):
    op = ir.op
    if op in UNARY:
        return UNARY[op](args[0])
    if op in BINARY:
        return BINARY[op](args[0], args[1])
    if op == "cmp":
        return np.where(CMP[ir.a("op")](args[0], args[1]), U(0xFFFFFFFF), U(0))
    if op == "select":
        return np.where(args[0] != 0, args[1], args[2])
    if op == "dot":
        a, b = ffrom(args[0]), ffrom(args[1])
        return fbits(np.sum(a * b, axis=1, keepdims=True).astype(F))
    if op in INT_EVAL:
        return INT_EVAL[op](*args).astype(U)
    if op == "iabs":
        return np.abs(args[0].view(np.int32)).view(U)
    raise ValueError(op)
