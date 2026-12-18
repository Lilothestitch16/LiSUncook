"""Numeric evaluation: of IR graphs, and an independent bit-exact DXBC
interpreter used to verify the lifting."""
import numpy as np

from .ir import UNARY, BINARY, CMP, INT_EVAL, F, U, fbits, ffrom
from ..dxbc import OP, COORD_DIM


def tex_fn(slot_key, coords):
    """Deterministic pseudo-random 'texture': coords float32 (S,k) -> uint32 (S,4) in [0,1)."""
    c = coords.astype(np.float64)
    seed = (hash(slot_key) % 1000) * 0.137
    out = np.empty((c.shape[0], 4), dtype=F)
    for ch in range(4):
        h = np.zeros(c.shape[0])
        for k in range(c.shape[1]):
            h += c[:, k] * (12.9898 + 7.17 * k + 3.3 * ch)
        out[:, ch] = 0.5 + 0.45 * np.sin(h * 0.37 + seed + ch * 1.7)
    return fbits(out)


class Env:
    """Random leaf values shared by graph evaluation and the interpreter."""

    def __init__(self, samples=64, seed=1):
        self.S = samples
        self.rng = np.random.default_rng(seed)
        self._cache = {}
        self.cb_override = {}   # (slot, index) -> float4 constant
        self.cb_provider = None  # fn(slot, index) -> float32 (S,4) or None
        self.tex_key = lambda slot: slot

    def _rand(self, key, lo=-1.0, hi=1.0, width=4):
        if key not in self._cache:
            self._cache[key] = fbits(self.rng.uniform(lo, hi, (self.S, width)).astype(F))
        return self._cache[key]

    def cb(self, slot, index):
        ov = self.cb_override.get((slot, index))
        if ov is not None:
            return fbits(np.tile(np.array(ov, dtype=F), (self.S, 1)))
        if self.cb_provider:
            v = self.cb_provider(slot, index)
            if v is not None:
                return fbits(np.asarray(v, dtype=F))
        return self._rand(("cb", slot, index), 0.05, 1.0)

    def input(self, reg):
        return self._rand(("in", reg), -1.0, 1.0)

    def special(self, t):
        return self._rand(("sv", t), 0.0, 1.0)

    def svpos(self, reg):
        return self._rand(("in", reg), 1.0, 500.0)

    def sample(self, slot, coords):
        return tex_fn(self.tex_key(slot), ffrom(coords))

    def load(self, slot, coords):
        return tex_fn(("load", slot), coords.view(np.int32).astype(F))

    def cb_dyn(self, slot, idx, base):
        i = idx.view(np.int32)[:, 0].astype(np.int64) + base
        out = np.empty((self.S, 4), dtype=U)
        for k in np.unique(i):
            sel = i == k
            out[sel] = self.cb(slot, int(k))[sel]
        return out

    def opaque(self, uid):
        return self._rand(("opaque", uid), 0.0, 1.0)


def eval_graph(g, env, inputs_special=None, needed=None):
    """Evaluate all nodes (or those reachable from `needed`). Returns dict id->(S,w) uint32."""
    vals = {}
    order = g.nodes if needed is None else topo(needed)
    for n in order:
        vals[n.id] = _eval_node(n, vals, env, inputs_special)
    return vals


def topo(roots):
    seen = set()
    out = []
    stack = [(r.node if hasattr(r, "node") else r, False) for r in roots]
    while stack:
        n, done = stack.pop()
        if done:
            out.append(n)
            continue
        if n.id in seen:
            continue
        seen.add(n.id)
        stack.append((n, True))
        for a in n.args:
            if a.node.id not in seen:
                stack.append((a.node, False))
    return out


def ref_val(vals, ref):
    v = vals[ref.node.id]
    return v[:, list(ref.comps)]


def _eval_node(n, vals, env, special):
    S = env.S
    op = n.op
    args = [ref_val(vals, a) for a in n.args]
    if op == "const":
        return np.tile(np.array(n.a("bits"), dtype=U), (S, 1))
    if op == "cb":
        return env.cb(n.a("slot"), n.a("index"))
    if op == "in":
        if special and n.a("reg") in special:
            return special[n.a("reg")]
        return env.input(n.a("reg"))
    if op == "sv":
        return env.special(n.a("type"))
    if op == "sample":
        return env.sample(n.a("slot"), args[0])
    if op == "mvec":
        return fbits(env.mvec(n.a("i")))
    if op == "mscal":
        return fbits(env.mscal(n.a("j")))
    if op == "load":
        return env.load(n.a("slot"), args[0])
    if op == "cb_dyn":
        return env.cb_dyn(n.a("slot"), args[0], n.a("base"))
    if op == "opaque":
        return env.opaque(("node", n.op, n.a("uid", n.id)))
    if op in UNARY:
        return UNARY[op](args[0])
    if op in BINARY:
        return BINARY[op](args[0], args[1])
    if op == "dot":
        with np.errstate(all="ignore"):
            a, b = ffrom(args[0]), ffrom(args[1])
            s = a[:, 0] * b[:, 0]
            for k in range(1, a.shape[1]):
                s = s + a[:, k] * b[:, k]
            return fbits(s.astype(F))[:, None]
    if op == "cmp":
        return np.where(CMP[n.a("op")](args[0], args[1]), U(0xFFFFFFFF), U(0))
    if op == "select":
        return np.where(args[0] != 0, args[1], args[2])
    if op == "append":
        return np.concatenate(args, axis=1)
    if op == "iabs":
        return np.abs(args[0].view(np.int32)).view(U)
    if op in INT_EVAL:
        return INT_EVAL[op](*args).astype(U)
    raise ValueError("cannot evaluate op %s" % op)


# ---------------------------------------------------------------------------
# Independent interpreter (straight DXBC semantics, predicated control flow)
# ---------------------------------------------------------------------------
class Interp:
    def __init__(self, dx, env, svpos_reg=None):
        self.dx = dx
        self.env = env
        S = env.S
        self.S = S
        self.r = {}
        self.o = {}
        self.x = {}
        self.dims = {}
        self.icb = None
        self.svpos_reg = svpos_reg
        self.ok = True
        self.discard = np.zeros(S, dtype=bool)

    def _reg(self, store, k):
        if k not in store:
            store[k] = np.zeros((self.S, 4), dtype=U)
        return store[k]

    def src(self, op, comps_for, intmode=False):
        """comps_for: list of source components (after swizzle) per dest lane."""
        t = op.type
        if t == 4:
            v = np.array(op.imm, dtype=U)
            if len(v) == 1:
                v = np.repeat(v, 4)
            base = np.tile(v, (self.S, 1))
            sel = base[:, comps_for]
        else:
            if t == 0:
                base = self._reg(self.r, op.indices[0][0])
            elif t == 2:
                base = self._reg(self.o, op.indices[0][0])
            elif t == 1:
                base = self.env.input(op.indices[0][0])
            elif t == 8:
                slot = op.indices[0][0]
                imm, rel = op.indices[1]
                if rel is not None:
                    idx = self.src(rel, [rel.swizzle[0]], True)
                    base = self.env.cb_dyn(slot, idx, imm or 0)
                else:
                    base = self.env.cb(slot, imm)
            elif t == 9:
                imm, rel = op.indices[0]
                if rel is not None:
                    raise NotImplementedError("dynamic icb")
                base = np.tile(np.array(self.icb[imm * 4:imm * 4 + 4], dtype=U), (self.S, 1))
            elif t == 3:
                imm, rel = op.indices[1]
                if rel is not None:
                    raise NotImplementedError("dynamic x")
                base = self._reg(self.x, (op.indices[0][0], imm))
            else:
                base = self.env.special(t)
            if op.ncomp == 1:
                comps_for = [0] * len(comps_for)
            sel = base[:, comps_for]
        m = op.modifier
        if m:
            if intmode:
                v = sel.view(np.int32)
                if m & 2:
                    v = np.abs(v)
                if m & 1:
                    v = -v
                sel = v.view(U)
            else:
                f = ffrom(sel)
                if m & 2:
                    f = np.abs(f)
                if m & 1:
                    f = -f
                sel = fbits(f)
        return sel

    def lanes(self, d):
        m = d.mask if d.ncomp == 4 else 1
        return [i for i in range(4) if m & (1 << i)]

    def srcm(self, op, d, intmode=False):
        lanes = self.lanes(d)
        return self.src(op, [op.swizzle[c] for c in lanes] if op.type != 4 else lanes, intmode)

    def dst(self, d, val, active, sat=False):
        if d.type == 13:
            return
        if sat:
            val = fbits(np.where(np.isnan(ffrom(val)), F(0), np.clip(ffrom(val), 0, 1)))
        lanes = self.lanes(d)
        if d.type == 0:
            base = self._reg(self.r, d.indices[0][0])
        elif d.type == 2:
            base = self._reg(self.o, d.indices[0][0])
        elif d.type == 3:
            base = self._reg(self.x, (d.indices[0][0], d.indices[1][0]))
        elif d.type in (12, 38, 39):
            base = self._reg(self.o, "depth")
            lanes = [0]
        else:
            return
        if val.shape[1] == 1 and len(lanes) > 1:
            val = np.repeat(val, len(lanes), axis=1)
        for k, c in enumerate(lanes):
            base[:, c] = np.where(active, val[:, k], base[:, c])

    def run(self):
        prog = self.dx.program
        for ins in prog.instructions:
            if ins.opcode == OP["CUSTOMDATA"] and ins.extra.get("class") == 3:
                self.icb = ins.raw
            if ins.name == "DCL_RESOURCE":
                self.dims[ins.operands[0].indices[0][0]] = ins.extra["dim"]
        active = np.ones(self.S, dtype=bool)
        stack = []
        for ins in prog.instructions:
            nm = ins.name
            if nm.startswith("DCL_") or ins.opcode == OP["CUSTOMDATA"]:
                continue
            if nm == "LOOP" or nm == "SWITCH":
                self.ok = False
                return self
            if nm == "IF":
                c = self.src(ins.operands[0], [ins.operands[0].swizzle[0]], True)[:, 0] != 0
                if not ins.test_nz:
                    c = ~c
                stack.append((active, c))
                active = active & c
                continue
            if nm == "ELSE":
                prev, c = stack[-1]
                active = prev & ~c
                continue
            if nm == "ENDIF":
                active, _ = stack.pop()
                continue
            if nm == "RET":
                if not stack:
                    break
                active = np.zeros_like(active)
                continue
            if nm == "DISCARD":
                c = self.src(ins.operands[0], [ins.operands[0].swizzle[0]], True)[:, 0] != 0
                if not ins.test_nz:
                    c = ~c
                self.discard |= active & c
                continue
            try:
                self.exec(ins, active)
            except NotImplementedError:
                self.ok = False
                return self
        return self

    def exec(self, ins, act):
        nm = ins.name
        ops = ins.operands
        d = ops[0] if ops else None
        sat = ins.saturate
        from .lifter import FLOAT_UN, FLOAT_BIN, CMPS, INT_BIN, INT_UN
        if nm in FLOAT_UN:
            a = self.srcm(ops[1], d)
            self.dst(d, a if FLOAT_UN[nm] is None else UNARY[FLOAT_UN[nm]](a), act, sat)
        elif nm in FLOAT_BIN:
            self.dst(d, BINARY[FLOAT_BIN[nm]](self.srcm(ops[1], d), self.srcm(ops[2], d)), act, sat)
        elif nm == "MAD":
            a, b, c = (self.srcm(x, d) for x in ops[1:4])
            with np.errstate(all="ignore"):
                r = fbits((ffrom(a) * ffrom(b)).astype(F) + ffrom(c))
            self.dst(d, r, act, sat)
        elif nm in ("DP2", "DP3", "DP4"):
            k = int(nm[2])
            a = ffrom(self.src(ops[1], list(range(k)) if ops[1].type == 4 else list(ops[1].swizzle[:k])))
            b = ffrom(self.src(ops[2], list(range(k)) if ops[2].type == 4 else list(ops[2].swizzle[:k])))
            with np.errstate(all="ignore"):
                s = a[:, 0] * b[:, 0]
                for i in range(1, k):
                    s = s + a[:, i] * b[:, i]
            self.dst(d, fbits(s.astype(F))[:, None], act, sat)
        elif nm in CMPS:
            ints = nm[0] in "IU"
            r = CMP[CMPS[nm]](self.srcm(ops[1], d, ints), self.srcm(ops[2], d, ints))
            self.dst(d, np.where(r, U(0xFFFFFFFF), U(0)), act)
        elif nm == "MOVC":
            c = self.srcm(ops[1], d, True)
            self.dst(d, np.where(c != 0, self.srcm(ops[2], d), self.srcm(ops[3], d)), act, sat)
        elif nm in ("AND", "OR"):
            f = INT_EVAL[nm.lower()]
            self.dst(d, f(self.srcm(ops[1], d, True), self.srcm(ops[2], d, True)), act)
        elif nm == "NOT":
            self.dst(d, ~self.srcm(ops[1], d, True), act)
        elif nm in INT_BIN:
            self.dst(d, INT_EVAL[INT_BIN[nm]](self.srcm(ops[1], d, True), self.srcm(ops[2], d, True)).astype(U), act)
        elif nm in INT_UN:
            self.dst(d, INT_EVAL[INT_UN[nm]](self.srcm(ops[1], d, nm not in ("FTOI", "FTOU", "F32TOF16"))).astype(U), act,
                     sat and nm in ("ITOF", "UTOF"))
        elif nm in ("IMAD", "UMAD"):
            self.dst(d, INT_EVAL[nm.lower()](*(self.srcm(x, d, True) for x in ops[1:4])).astype(U), act)
        elif nm in ("IMUL", "UMUL"):
            lo = ops[1]
            if lo.type != 13:
                self.dst(lo, INT_EVAL["imul"](self.srcm(ops[2], lo, True), self.srcm(ops[3], lo, True)).astype(U), act)
            if d.type != 13:
                raise NotImplementedError
        elif nm == "UDIV":
            for k, dd in enumerate(ops[:2]):
                if dd.type != 13:
                    self.dst(dd, INT_EVAL["udiv" if k == 0 else "urem"](self.srcm(ops[2], dd, True), self.srcm(ops[3], dd, True)), act)
        elif nm == "SINCOS":
            for k, dd in enumerate(ops[:2]):
                if dd.type != 13:
                    self.dst(dd, UNARY["sin" if k == 0 else "cos"](self.srcm(ops[2], dd)), act, sat)
        elif nm in ("SAMPLE", "SAMPLE_L", "SAMPLE_B", "SAMPLE_D", "SAMPLE_C", "SAMPLE_C_LZ"):
            coord, rop = ops[1], ops[2]
            slot = rop.indices[0][0]
            dim = ins.res_dim or self.dims.get(slot, 3)
            k = COORD_DIM.get(dim, 2)
            c = self.src(coord, list(range(k)) if coord.type == 4 else list(coord.swizzle[:k]))
            res = self.env.sample(slot, c)
            lanes = self.lanes(d)
            self.dst(d, res[:, [rop.swizzle[l] for l in lanes]], act, sat)
        elif nm in ("LD", "LD_MS"):
            coord, rop = ops[1], ops[2]
            c = self.src(coord, [0, 1, 2, 3] if coord.type == 4 else list(coord.swizzle), True)
            res = self.env.load(rop.indices[0][0], c)
            self.dst(d, res[:, [rop.swizzle[l] for l in self.lanes(d)]], act)
        else:
            raise NotImplementedError(nm)
