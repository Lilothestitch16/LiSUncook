"""Symbolic execution of DXBC into the vector IR (if/else become selects)."""
from .ir import Graph, Ref
from ..dxbc import OP, COORD_DIM, OFFSET_DIM, NO_INDEX_TYPES

FLOAT_UN = {"MOV": None, "FRC": "frc", "RSQ": "rsq", "SQRT": "sqrt", "EXP": "exp2", "LOG": "log2",
            "RCP": "rcp", "ROUND_NE": "round", "ROUND_NI": "floor", "ROUND_PI": "ceil",
            "ROUND_Z": "trunc", "DERIV_RTX": "ddx", "DERIV_RTY": "ddy", "DERIV_RTX_COARSE": "ddx",
            "DERIV_RTX_FINE": "ddx", "DERIV_RTY_COARSE": "ddy", "DERIV_RTY_FINE": "ddy"}
FLOAT_BIN = {"ADD": "add", "MUL": "mul", "DIV": "div", "MIN": "min", "MAX": "max"}
CMPS = {"EQ": "eq", "NE": "ne", "LT": "lt", "GE": "ge", "IEQ": "ieq", "INE": "ine", "ILT": "ilt",
        "IGE": "ige", "ULT": "ult", "UGE": "uge"}
INT_BIN = {"IADD": "iadd", "ISHL": "ishl", "ISHR": "ishr", "USHR": "ushr", "IMAX": "imax",
           "IMIN": "imin", "UMAX": "umax", "UMIN": "umin", "XOR": "xor"}
INT_UN = {"INEG": "ineg", "ITOF": "itof", "UTOF": "utof", "FTOI": "ftoi", "FTOU": "ftou",
          "F16TOF32": "f16tof32", "F32TOF16": "f32tof16", "COUNTBITS": "countbits"}


class LiftError(Exception):
    pass


class Context:
    """Supplies leaf nodes. Subclass to attach UE semantics."""

    def __init__(self, g):
        self.g = g

    def cb(self, slot, index):
        return self.g.node("cb", (), 4, {"slot": slot, "index": index}).ref()

    def cb_dynamic(self, slot, index_ref, base):
        return self.g.node("cb_dyn", (index_ref,), 4, {"slot": slot, "base": base}).ref()

    def input(self, reg):
        return self.g.node("in", (), 4, {"reg": reg}).ref()

    def special(self, optype):
        return self.g.node("sv", (), 4, {"type": optype}).ref()

    def sample(self, op, slot, sampler, coord, extra, offset):
        attrs = {"op": op, "slot": slot, "sampler": sampler}
        if offset:
            attrs["offset"] = tuple(offset)
        return self.g.node("sample", (coord,) + tuple(extra), 4, attrs).ref()

    def load(self, slot, coord, extra):
        return self.g.node("load", (coord,) + tuple(extra), 4, {"slot": slot}).ref()

    def opaque(self, why):
        return self.g.node("opaque", (), 4, {"why": why, "uid": len(self.g.nodes)}).ref()


class Lifter:
    def __init__(self, dx, ctx=None):
        self.dx = dx
        self.g = ctx.g if ctx else Graph()
        self.ctx = ctx or Context(self.g)
        self.regs = {}        # ('r'|'o'|'x', reg, comp) -> scalar Ref
        self.cond_stack = []  # path conditions (mask Refs)
        self.discards = []    # (path condition list, mask ref)
        self.resources = {}
        self.warnings = []

    # ------------------------------------------------------------------ fetch
    def _scalar_of(self, op, comp):
        g = self.g
        t = op.type
        if t == 4:
            vals = op.imm
            return g.const_bits([vals[comp] if len(vals) > 1 else vals[0]])
        if t in (0, 2):
            reg = op.indices[0][0]
            key = ("r" if t == 0 else "o", reg, comp)
            r = self.regs.get(key)
            if r is None:
                r = g.const([0.0])  # uninitialised: D3D gives undefined, use 0
            return r
        if t == 3:
            reg = op.indices[0][0]
            imm, rel = op.indices[1]
            if rel is not None:
                return self.ctx.opaque("dynamic indexable temp").scalar(comp)
            r = self.regs.get(("x", reg * 4096 + imm, comp))
            return r if r is not None else g.const([0.0])
        if t == 1:
            if len(op.indices) != 1 or op.indices[0][1] is not None:
                return self.ctx.opaque("indexed input").scalar(comp)
            return self.ctx.input(op.indices[0][0]).scalar(comp)
        if t == 8:
            slot = op.indices[0][0]
            imm, rel = op.indices[1]
            if rel is not None:
                idx = self.fetch(rel, 1)
                return self.ctx.cb_dynamic(slot, idx, imm or 0).scalar(comp)
            return self.ctx.cb(slot, imm).scalar(comp)
        if t == 9:
            imm, rel = op.indices[0]
            if rel is None and self.icb is not None:
                return g.const_bits([self.icb[imm * 4 + comp]])
            return self.ctx.opaque("icb").scalar(comp)
        if t in NO_INDEX_TYPES or t in (11,):
            return self.ctx.special(t).scalar(comp)
        return self.ctx.opaque("operand type %d" % t).scalar(comp)

    def fetch(self, op, n, comps=None, mask=None, apply_mod=True):
        if comps is None:
            if mask is not None:
                comps = op.comps_for_mask(mask)
            else:
                comps = list(op.swizzle[:n])
        if op.ncomp == 1 and op.type != 4:
            comps = [0] * len(comps)
        if op.type == 4 and len(op.imm) == 1:
            comps = [0] * len(comps)
        scal = [self._scalar_of(op, c) for c in comps]
        v = self.g.vec(scal)
        if apply_mod:
            if op.modifier & 2:
                v = self.g.unary("abs", v)
            if op.modifier & 1:
                v = self.g.unary("neg", v)
        return v

    def fetch_int(self, op, n, comps=None, mask=None):
        v = self.fetch(op, n, comps, mask, apply_mod=False)
        if op.modifier & 2:
            v = self.g.generic("iabs", (v,), v.width)
        if op.modifier & 1:
            v = self.g.generic("ineg", (v,), v.width)
        return v

    # ------------------------------------------------------------------ store
    def _dmask(self, d):
        return d.mask if d.ncomp == 4 else 1

    def store(self, d, val, sat=False):
        """val: vector Ref with one component per set mask bit (or width 1 to broadcast)."""
        if d.type == 13:
            return
        if sat:
            val = self.g.unary("sat", val)
        m = self._dmask(d)
        comps = [i for i in range(4) if m & (1 << i)]
        if val.width == 1 and len(comps) > 1:
            val = Ref(val.node, val.comps * len(comps))
        t = d.type
        for k, c in enumerate(comps):
            s = val.scalar(k)
            if t == 0:
                self.regs[("r", d.indices[0][0], c)] = s
            elif t == 2:
                self.regs[("o", d.indices[0][0], c)] = s
            elif t == 3:
                imm, rel = d.indices[1]
                if rel is not None:
                    self.warnings.append("dynamic store to indexable temp ignored")
                    continue
                self.regs[("x", d.indices[0][0] * 4096 + imm, c)] = s
            elif t in (12, 38, 39):
                self.regs[("depth", 0, 0)] = s
            elif t == 15:
                self.regs[("omask", 0, 0)] = s

    # ------------------------------------------------------------------ run
    def run(self):
        prog = self.dx.program
        self.icb = None
        for ins in prog.instructions:
            if ins.opcode == OP["CUSTOMDATA"] and ins.extra.get("class") == 3:
                self.icb = ins.raw
            if ins.name == "DCL_RESOURCE":
                self.resources[ins.operands[0].indices[0][0]] = ins.extra["dim"]
        stack = []
        insts = prog.instructions
        i = 0
        while i < len(insts):
            ins = insts[i]
            nm = ins.name
            if nm.startswith("DCL_") or ins.opcode == OP["CUSTOMDATA"] or nm in ("NOP", "LABEL"):
                i += 1
                continue
            if nm == "IF":
                c = self._as_mask(ins.operands[0], ins.test_nz)
                stack.append({"cond": c, "pre": dict(self.regs), "then": None})
                self.cond_stack.append(c)
            elif nm == "ELSE":
                fr = stack[-1]
                fr["then"] = self.regs
                self.regs = dict(fr["pre"])
                self.cond_stack[-1] = self.g.generic("not", (fr["cond"],), fr["cond"].width)
            elif nm == "ENDIF":
                fr = stack.pop()
                self.cond_stack.pop()
                if fr["then"] is None:
                    then_r, else_r = self.regs, fr["pre"]
                else:
                    then_r, else_r = fr["then"], self.regs
                merged = {}
                for k in set(then_r) | set(else_r):
                    a = then_r.get(k)
                    b = else_r.get(k)
                    if a is None:
                        a = self.g.const([0.0])
                    if b is None:
                        b = self.g.const([0.0])
                    merged[k] = a if a == b else self.g.select(fr["cond"], a, b)
                self.regs = merged
            elif nm == "LOOP":
                j = self._match_end(insts, i, "LOOP", "ENDLOOP")
                self._opaque_region(insts[i:j + 1], "loop")
                self.warnings.append("loop at instruction %d treated as opaque" % i)
                i = j + 1
                continue
            elif nm == "SWITCH":
                j = self._match_end(insts, i, "SWITCH", "ENDSWITCH")
                self._opaque_region(insts[i:j + 1], "switch")
                self.warnings.append("switch treated as opaque")
                i = j + 1
                continue
            elif nm in ("RET",):
                if not stack:
                    break
            elif nm == "RETC":
                pass
            elif nm == "DISCARD":
                m = self._as_mask(ins.operands[0], ins.test_nz)
                self.discards.append((list(self.cond_stack), m))
            else:
                self.step(ins)
            i += 1
        return self

    def _match_end(self, insts, i, open_nm, close_nm):
        depth = 0
        for j in range(i, len(insts)):
            if insts[j].name == open_nm:
                depth += 1
            elif insts[j].name == close_nm:
                depth -= 1
                if depth == 0:
                    return j
        return len(insts) - 1

    def _opaque_region(self, region, why):
        for ins in region:
            if ins.name.startswith("DCL_") or not ins.operands:
                continue
            d = ins.operands[0]
            if d.type in (0, 2, 3) and not ins.name.startswith(("STORE", "ATOMIC", "IF", "BREAK", "CASE", "SWITCH", "CONTINUE", "RET", "DISCARD")):
                op = self.ctx.opaque(why)
                self.store(d, op.sub([i for i in range(4) if self._dmask(d) & (1 << i)]) if d.ncomp == 4 else op.scalar(0))
            if ins.name in ("SINCOS", "UDIV", "IMUL", "UMUL", "SWAPC") and len(ins.operands) > 1:
                d2 = ins.operands[1]
                if d2.type in (0, 2):
                    op = self.ctx.opaque(why)
                    self.store(d2, op.sub([i for i in range(4) if self._dmask(d2) & (1 << i)]) if d2.ncomp == 4 else op.scalar(0))

    def _as_mask(self, op, nz):
        v = self.fetch(op, 1, apply_mod=False)
        if v.node.op == "cmp" or (v.node.op in ("and", "or", "xor", "not") and v.node.tag == "mask"):
            m = v
        else:
            m = self.g.cmp("ine", v, self.g.const_bits([0]))
        if not nz:
            m = self.g.generic("not", (m,), m.width)
        if m.node.op == "not":
            m.node.tag = "mask"
        return m

    # ------------------------------------------------------------------ ops
    def step(self, ins):
        g = self.g
        nm = ins.name
        ops = ins.operands
        sat = ins.saturate
        d = ops[0] if ops else None
        m = self._dmask(d) if d is not None and d.type != 13 else 0xF

        if nm in FLOAT_UN:
            a = self.fetch(ops[1], 0, mask=m)
            r = a if FLOAT_UN[nm] is None else g.unary(FLOAT_UN[nm], a)
            self.store(d, r, sat)
            return
        if nm in FLOAT_BIN:
            a = self.fetch(ops[1], 0, mask=m)
            b = self.fetch(ops[2], 0, mask=m)
            self.store(d, g.binary(FLOAT_BIN[nm], a, b), sat)
            return
        if nm == "MAD":
            a, b, c = (self.fetch(x, 0, mask=m) for x in ops[1:4])
            self.store(d, g.binary("add", g.binary("mul", a, b), c), sat)
            return
        if nm in ("DP2", "DP3", "DP4"):
            k = int(nm[2])
            a = self.fetch(ops[1], k, comps=list(range(k)) if ops[1].type == 4 else list(ops[1].swizzle[:k]))
            b = self.fetch(ops[2], k, comps=list(range(k)) if ops[2].type == 4 else list(ops[2].swizzle[:k]))
            self.store(d, g.dot(a, b), sat)
            return
        if nm in CMPS:
            ints = nm[0] in "IU"
            f = self.fetch_int if ints else self.fetch
            a = f(ops[1], 0, mask=m)
            b = f(ops[2], 0, mask=m)
            self.store(d, g.cmp(CMPS[nm], a, b))
            return
        if nm == "MOVC":
            c = self.fetch(ops[1], 0, mask=m, apply_mod=False)
            mask = c if c.node.op == "cmp" or c.node.tag == "mask" else g.cmp("ine", c, g.const_bits([0] * c.width))
            self.store(d, g.select(mask, self.fetch(ops[2], 0, mask=m), self.fetch(ops[3], 0, mask=m)), sat)
            return
        if nm in ("AND", "OR"):
            a = self.fetch_int(ops[1], 0, mask=m)
            b = self.fetch_int(ops[2], 0, mask=m)
            am = a.node.op == "cmp" or a.node.tag == "mask"
            bm = b.node.op == "cmp" or b.node.tag == "mask"
            if nm == "AND" and am and not bm:
                self.store(d, g.select(a, b, g.const_bits([0] * a.width)))
                return
            if nm == "AND" and bm and not am:
                self.store(d, g.select(b, a, g.const_bits([0] * a.width)))
                return
            r = g.generic(nm.lower(), (a, b), a.width)
            if am and bm:
                r.node.tag = "mask"
            self.store(d, r)
            return
        if nm == "NOT":
            a = self.fetch_int(ops[1], 0, mask=m)
            r = g.generic("not", (a,), a.width)
            if a.node.op == "cmp" or a.node.tag == "mask":
                r.node.tag = "mask"
            self.store(d, r)
            return
        if nm in INT_BIN:
            a = self.fetch_int(ops[1], 0, mask=m)
            b = self.fetch_int(ops[2], 0, mask=m)
            self.store(d, g.generic(INT_BIN[nm], (a, b), a.width))
            return
        if nm in INT_UN:
            a = (self.fetch if nm in ("FTOI", "FTOU", "F32TOF16") else self.fetch_int)(ops[1], 0, mask=m)
            self.store(d, g.generic(INT_UN[nm], (a,), a.width), sat if nm in ("ITOF", "UTOF", "F16TOF32") else False)
            return
        if nm in ("IMAD", "UMAD"):
            a, b, c = (self.fetch_int(x, 0, mask=m) for x in ops[1:4])
            self.store(d, g.generic(nm.lower(), (a, b, c), a.width))
            return
        if nm in ("IMUL", "UMUL"):
            lo = ops[1]
            if lo.type != 13:
                ml = self._dmask(lo)
                a = self.fetch_int(ops[2], 0, mask=ml)
                b = self.fetch_int(ops[3], 0, mask=ml)
                self.store(lo, g.generic("imul", (a, b), a.width))
            if d.type != 13:
                self.store(d, self.ctx.opaque("mul high").sub(range(bin(m).count("1"))))
            return
        if nm == "UDIV":
            for k, dd in enumerate(ops[:2]):
                if dd.type == 13:
                    continue
                mm = self._dmask(dd)
                a = self.fetch_int(ops[2], 0, mask=mm)
                b = self.fetch_int(ops[3], 0, mask=mm)
                self.store(dd, g.generic("udiv" if k == 0 else "urem", (a, b), a.width))
            return
        if nm == "SINCOS":
            for k, dd in enumerate(ops[:2]):
                if dd.type == 13:
                    continue
                a = self.fetch(ops[2], 0, mask=self._dmask(dd))
                self.store(dd, g.unary("sin" if k == 0 else "cos", a), sat)
            return
        if nm in ("SAMPLE", "SAMPLE_L", "SAMPLE_B", "SAMPLE_D", "SAMPLE_C", "SAMPLE_C_LZ", "GATHER4"):
            coord, rop, sop = ops[1], ops[2], ops[3]
            slot = rop.indices[0][0]
            dim = ins.res_dim or self.resources.get(slot, 3)
            k = COORD_DIM.get(dim, 2)
            c = self.fetch(coord, k, comps=list(range(k)) if coord.type == 4 else list(coord.swizzle[:k]))
            extra = []
            if nm in ("SAMPLE_L", "SAMPLE_B", "SAMPLE_C", "SAMPLE_C_LZ"):
                extra.append(self.fetch(ops[4], 1))
            if nm == "SAMPLE_D":
                gk = OFFSET_DIM.get(dim, 2)
                for gop in ops[4:6]:
                    extra.append(self.fetch(gop, gk, comps=list(range(gk)) if gop.type == 4 else list(gop.swizzle[:gk])))
            off = ins.aoffimmi if ins.aoffimmi and any(ins.aoffimmi) else None
            smp = sop.indices[0][0]
            if nm == "GATHER4":
                extra.append(g.const([float(sop.swizzle[0])]))
            r = self.ctx.sample(nm, slot, smp, c, extra, off)
            comps = rop.comps_for_mask(m)
            if nm in ("SAMPLE_C", "SAMPLE_C_LZ"):
                comps = [0] * bin(m).count("1")
            self.store(d, r.sub(comps), sat)
            return
        if nm in ("LD", "LD_MS"):
            coord, rop = ops[1], ops[2]
            slot = rop.indices[0][0]
            c = self.fetch_int(coord, 4, comps=[0, 1, 2, 3] if coord.type == 4 else list(coord.swizzle))
            extra = [self.fetch_int(ops[3], 1)] if nm == "LD_MS" else []
            r = self.ctx.load(slot, c, extra)
            self.store(d, r.sub(rop.comps_for_mask(m)))
            return
        if nm in ("SWAPC",):
            for dd in ops[:2]:
                if dd.type != 13:
                    self.store(dd, self.ctx.opaque("swapc").sub([i for i in range(4) if self._dmask(dd) & (1 << i)]))
            return
        if nm in ("EMIT", "CUT", "EMIT_STREAM", "CUT_STREAM", "EMITTHENCUT", "EMITTHENCUT_STREAM",
                  "SYNC", "BREAK", "BREAKC", "CONTINUE", "CONTINUEC"):
            return
        # anything else: opaque result
        if d is not None and d.type in (0, 2, 3):
            self.store(d, self.ctx.opaque(nm.lower()).sub([i for i in range(4) if m & (1 << i)]))
        self.warnings.append("opaque instruction %s" % nm)

    # ------------------------------------------------------------------ outputs
    def output(self, reg, comps):
        return self.g.vec([self.regs.get(("o", reg, c)) or self.g.const([0.0]) for c in comps])
