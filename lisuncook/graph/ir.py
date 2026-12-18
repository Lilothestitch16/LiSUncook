"""Vector dataflow IR used to lift shaders back into material graphs.

Every value is held as raw 32-bit patterns (numpy uint32) so evaluation is
bit-exact with the GPU semantics; float ops reinterpret the bits.
"""
import numpy as np

F = np.float32
U = np.uint32


def fbits(x):
    return np.asarray(x, dtype=F).view(U)


def ffrom(b):
    return np.asarray(b, dtype=U).view(F)


class Ref(tuple):
    """(node, comps) -- a swizzled view of a node's components."""
    __slots__ = ()

    def __new__(cls, node, comps):
        return tuple.__new__(cls, (node, tuple(comps)))

    @property
    def node(self):
        return self[0]

    @property
    def comps(self):
        return self[1]

    @property
    def width(self):
        return len(self[1])

    def sub(self, idx):
        return Ref(self.node, [self.comps[i] for i in idx])

    def scalar(self, i):
        return Ref(self.node, (self.comps[i],))

    def scalars(self):
        return [Ref(self.node, (c,)) for c in self.comps]


class Node:
    __slots__ = ("id", "op", "args", "width", "attrs", "key", "users", "tag")

    def __init__(self, nid, op, args, width, attrs):
        self.id = nid
        self.op = op
        self.args = args
        self.width = width
        self.attrs = attrs
        self.tag = None

    def a(self, k, default=None):
        for kk, v in self.attrs:
            if kk == k:
                return v
        return default

    def ref(self, comps=None):
        return Ref(self, range(self.width) if comps is None else comps)

    def __repr__(self):
        return "N%d:%s%s" % (self.id, self.op, dict(self.attrs) if self.attrs else "")


# float-typed component-wise ops and their numpy implementation on float32
def _f1(fn):
    def run(a):
        with np.errstate(all="ignore"):
            return fbits(fn(ffrom(a)).astype(F))
    return run


def _f2(fn):
    def run(a, b):
        with np.errstate(all="ignore"):
            return fbits(fn(ffrom(a), ffrom(b)).astype(F))
    return run


def _rsq(x):
    return F(1) / np.sqrt(x)


def _round_ne(x):
    return np.round(x)


def _fmax(a, b):  # D3D max: NaN -> other operand
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.maximum(a, b)))


def _fmin(a, b):
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.minimum(a, b)))


def _sat(x):
    return np.where(np.isnan(x), F(0), np.clip(x, F(0), F(1)))


def _frc(x):
    return x - np.floor(x)


UNARY = {
    "neg": _f1(lambda x: -x), "abs": _f1(np.abs), "sat": _f1(_sat), "sqrt": _f1(np.sqrt),
    "rsq": _f1(_rsq), "rcp": _f1(lambda x: F(1) / x), "exp2": _f1(np.exp2), "log2": _f1(np.log2),
    "frc": _f1(_frc), "floor": _f1(np.floor), "ceil": _f1(np.ceil), "round": _f1(_round_ne),
    "trunc": _f1(np.trunc), "sin": _f1(np.sin), "cos": _f1(np.cos),
    "ddx": _f1(lambda x: np.zeros_like(x)), "ddy": _f1(lambda x: np.zeros_like(x)),
}
BINARY = {
    "add": _f2(lambda a, b: a + b), "mul": _f2(lambda a, b: a * b), "div": _f2(lambda a, b: a / b),
    "min": _f2(_fmin), "max": _f2(_fmax),
}
CMP = {
    "lt": lambda a, b: ffrom(a) < ffrom(b), "ge": lambda a, b: ffrom(a) >= ffrom(b),
    "eq": lambda a, b: ffrom(a) == ffrom(b), "ne": lambda a, b: ffrom(a) != ffrom(b),
    "ilt": lambda a, b: a.view(np.int32) < b.view(np.int32),
    "ige": lambda a, b: a.view(np.int32) >= b.view(np.int32),
    "ieq": lambda a, b: a == b, "ine": lambda a, b: a != b,
    "ult": lambda a, b: a < b, "uge": lambda a, b: a >= b,
}
MASK_OPS = {"and", "or", "xor", "not"}


class Graph:
    def __init__(self):
        self.nodes = []
        self._cse = {}

    # ------------------------------------------------------------------ build
    def node(self, op, args=(), width=1, attrs=()):
        args = tuple(args)
        attrs = tuple(sorted(attrs.items())) if isinstance(attrs, dict) else tuple(attrs)
        key = (op, tuple((a.node.id, a.comps) for a in args), width, attrs)
        n = self._cse.get(key)
        if n is not None:
            return n
        n = Node(len(self.nodes), op, args, width, attrs)
        self.nodes.append(n)
        self._cse[key] = n
        return n

    def const_bits(self, bits):
        bits = tuple(int(b) & 0xFFFFFFFF for b in bits)
        return self.node("const", (), len(bits), {"bits": bits}).ref()

    def const(self, vals):
        return self.const_bits([int(fbits(F(v))) for v in vals])

    # constant helpers
    @staticmethod
    def const_vals(ref):
        n = ref.node
        if n.op != "const":
            return None
        bits = n.a("bits")
        return [float(ffrom(U(bits[c]))) for c in ref.comps]

    @staticmethod
    def const_bitvals(ref):
        n = ref.node
        if n.op != "const":
            return None
        bits = n.a("bits")
        return [bits[c] for c in ref.comps]

    def is_const(self, ref, value=None):
        v = self.const_vals(ref)
        if v is None:
            return False
        if value is None:
            return True
        return all(x == value for x in v)

    # vector assembly ------------------------------------------------------
    @staticmethod
    def resolve(s):
        """Follow a single-lane Ref through append nodes to its source lane."""
        while s.node.op == "append":
            c = s.comps[0]
            for a in s.node.args:
                if c < a.width:
                    s = Ref(a.node, (a.comps[c],))
                    break
                c -= a.width
        return s

    def vec(self, scalars):
        """Build a vector Ref from scalar Refs (merging runs from the same node)."""
        if not scalars:
            raise ValueError("empty vector")
        scalars = [self.resolve(s) for s in scalars]
        if all(s.node is scalars[0].node for s in scalars):
            return Ref(scalars[0].node, [s.comps[0] for s in scalars])
        if all(s.node.op == "const" for s in scalars):
            return self.const_bits([s.node.a("bits")[s.comps[0]] for s in scalars])
        parts = []
        for s in scalars:
            if parts and parts[-1][0] is s.node:
                parts[-1][1].append(s.comps[0])
            else:
                parts.append([s.node, [s.comps[0]]])
        refs = [Ref(n, c) for n, c in parts]
        return self.node("append", refs, len(scalars)).ref()

    # ------------------------------------------------------------- ops w/ fold
    def unary(self, op, a):
        if a.node.op == "const":
            return self.const_bits(UNARY[op](np.array(self.const_bitvals(a), dtype=U)))
        if op == "neg" and a.node.op == "neg":
            return a.node.args[0].sub(a.comps) if False else Ref(a.node.args[0].node, [a.node.args[0].comps[c] for c in a.comps])
        if op == "sat" and a.node.op == "sat":
            return a
        return self.node(op, (a,), a.width).ref()

    def binary(self, op, a, b):
        if a.node.op == "const" and b.node.op == "const":
            return self.const_bits(BINARY[op](np.array(self.const_bitvals(a), dtype=U),
                                              np.array(self.const_bitvals(b), dtype=U)))
        if op == "add":
            if self.is_const(b, 0.0):
                return a
            if self.is_const(a, 0.0):
                return b
        if op == "mul":
            if self.is_const(b, 1.0):
                return a
            if self.is_const(a, 1.0):
                return b
            if self.is_const(a, 0.0) or self.is_const(b, 0.0):
                return self.const([0.0] * a.width)
        if op == "div" and self.is_const(b, 1.0):
            return a
        if op in ("add", "mul", "min", "max") and a.node.id > b.node.id and op != "add":
            a, b = b, a
        return self.node(op, (a, b), a.width).ref()

    def dot(self, a, b):
        if a.node.op == "const" and b.node.op == "const":
            av = np.array(self.const_vals(a), dtype=F)
            bv = np.array(self.const_vals(b), dtype=F)
            return self.const([float(np.sum(av * bv, dtype=F))])
        return self.node("dot", (a, b), 1).ref()

    def cmp(self, op, a, b):
        if a.node.op == "const" and b.node.op == "const":
            r = CMP[op](np.array(self.const_bitvals(a), dtype=U), np.array(self.const_bitvals(b), dtype=U))
            return self.const_bits([0xFFFFFFFF if x else 0 for x in r])
        return self.node("cmp", (a, b), a.width, {"op": op}).ref()

    def select(self, m, t, f):
        if m.node.op == "const":
            mb = self.const_bitvals(m)
            if all(x != 0 for x in mb):
                return t
            if all(x == 0 for x in mb):
                return f
        if t == f:
            return t
        return self.node("select", (m, t, f), t.width).ref()

    def generic(self, op, args, width, **attrs):
        if op in ("and", "or") and len(args) == 2:
            for x, y in (args, args[::-1]):
                if x.node.op == "const":
                    bits = self.const_bitvals(x)
                    if op == "and" and all(b == 0 for b in bits):
                        return self.const_bits([0] * width)
                    if op == "or" and all(b == 0 for b in bits):
                        return y
                    if op == "and" and all(b == 0xFFFFFFFF for b in bits) and y.node.op != "const":
                        return y
        if all(a.node.op == "const" for a in args) and op in INT_EVAL:
            vals = INT_EVAL[op](*[np.array(self.const_bitvals(a), dtype=U) for a in args], **attrs)
            return self.const_bits(vals)
        return self.node(op, args, width, attrs).ref()


# integer / bit ops (numpy on uint32)
def _i(x):
    return x.view(np.int32)


INT_EVAL = {
    "and": lambda a, b: a & b, "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b,
    "not": lambda a: ~a,
    "iadd": lambda a, b: (_i(a) + _i(b)).view(U), "imul": lambda a, b: (_i(a) * _i(b)).view(U),
    "ishl": lambda a, b: a << (b & 31), "ishr": lambda a, b: (_i(a) >> (b & 31)).view(U),
    "ushr": lambda a, b: a >> (b & 31), "ineg": lambda a: (-_i(a)).view(U),
    "imax": lambda a, b: np.maximum(_i(a), _i(b)).view(U), "imin": lambda a, b: np.minimum(_i(a), _i(b)).view(U),
    "umax": np.maximum, "umin": np.minimum,
    "udiv": lambda a, b: np.where(b == 0, U(0xFFFFFFFF), a // np.where(b == 0, 1, b)).astype(U),
    "urem": lambda a, b: np.where(b == 0, U(0xFFFFFFFF), a % np.where(b == 0, 1, b)).astype(U),
    "itof": lambda a: fbits(_i(a).astype(F)), "utof": lambda a: fbits(a.astype(F)),
    "ftoi": lambda a: _ftoi(a), "ftou": lambda a: _ftou(a),
    "imad": lambda a, b, c: (_i(a) * _i(b) + _i(c)).view(U),
    "umad": lambda a, b, c: (a * b + c).astype(U),
    "f16tof32": lambda a: fbits((a & 0xFFFF).astype(np.uint16).view(np.float16).astype(F)),
    "f32tof16": lambda a: ffrom(a).astype(np.float16).view(np.uint16).astype(U),
    "countbits": lambda a: np.array([bin(int(x)).count("1") for x in a.ravel()], dtype=U).reshape(a.shape),
}


def _ftoi(a):
    f = ffrom(a).astype(np.float64)
    f = np.where(np.isnan(f), 0, np.clip(f, -2147483648.0, 2147483647.0))
    return np.trunc(f).astype(np.int64).astype(np.int32).view(U)


def _ftou(a):
    f = ffrom(a).astype(np.float64)
    f = np.where(np.isnan(f), 0, np.clip(f, 0, 4294967295.0))
    return np.trunc(f).astype(np.uint64).astype(U)
