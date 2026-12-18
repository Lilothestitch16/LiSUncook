"""Pure-Python DXBC (Shader Model 4.x / 5.x) container parser, disassembler
and HLSL decompiler.

The decompiler emits compilable-style HLSL in the spirit of 3DMigoto's
decompiler: registers stay as float4 temporaries and every integer
operation is made explicit with asint/asuint/asfloat so the output is a
faithful, bit-exact translation of the bytecode.
"""
import re
import struct

# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
OPCODES = """ADD AND BREAK BREAKC CALL CALLC CASE CONTINUE CONTINUEC CUT DEFAULT DERIV_RTX
DERIV_RTY DISCARD DIV DP2 DP3 DP4 ELSE EMIT EMITTHENCUT ENDIF ENDLOOP ENDSWITCH EQ EXP FRC
FTOI FTOU GE IADD IF IEQ IGE ILT IMAD IMAX IMIN IMUL INE INEG ISHL ISHR ITOF LABEL LD LD_MS
LOG LOOP LT MAD MIN MAX CUSTOMDATA MOV MOVC MUL NE NOP NOT OR RESINFO RET RETC ROUND_NE
ROUND_NI ROUND_PI ROUND_Z RSQ SAMPLE SAMPLE_C SAMPLE_C_LZ SAMPLE_L SAMPLE_D SAMPLE_B SQRT
SWITCH SINCOS UDIV ULT UGE UMUL UMAD UMAX UMIN USHR UTOF XOR DCL_RESOURCE
DCL_CONSTANT_BUFFER DCL_SAMPLER DCL_INDEX_RANGE DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY
DCL_GS_INPUT_PRIMITIVE DCL_MAX_OUTPUT_VERTEX_COUNT DCL_INPUT DCL_INPUT_SGV DCL_INPUT_SIV
DCL_INPUT_PS DCL_INPUT_PS_SGV DCL_INPUT_PS_SIV DCL_OUTPUT DCL_OUTPUT_SGV DCL_OUTPUT_SIV
DCL_TEMPS DCL_INDEXABLE_TEMP DCL_GLOBAL_FLAGS RESERVED_107 LOD GATHER4 SAMPLE_POS SAMPLE_INFO
RESERVED_112 HS_DECLS HS_CONTROL_POINT_PHASE HS_FORK_PHASE HS_JOIN_PHASE EMIT_STREAM
CUT_STREAM EMITTHENCUT_STREAM INTERFACE_CALL BUFINFO DERIV_RTX_COARSE DERIV_RTX_FINE
DERIV_RTY_COARSE DERIV_RTY_FINE GATHER4_C GATHER4_PO GATHER4_PO_C RCP F32TOF16 F16TOF32
UADDC USUBB COUNTBITS FIRSTBIT_HI FIRSTBIT_LO FIRSTBIT_SHI UBFE IBFE BFI BFREV SWAPC
DCL_STREAM DCL_FUNCTION_BODY DCL_FUNCTION_TABLE DCL_INTERFACE
DCL_INPUT_CONTROL_POINT_COUNT DCL_OUTPUT_CONTROL_POINT_COUNT DCL_TESS_DOMAIN
DCL_TESS_PARTITIONING DCL_TESS_OUTPUT_PRIMITIVE DCL_HS_MAX_TESSFACTOR
DCL_HS_FORK_PHASE_INSTANCE_COUNT DCL_HS_JOIN_PHASE_INSTANCE_COUNT DCL_THREAD_GROUP
DCL_UAV_TYPED DCL_UAV_RAW DCL_UAV_STRUCTURED DCL_TGSM_RAW DCL_TGSM_STRUCTURED
DCL_RESOURCE_RAW DCL_RESOURCE_STRUCTURED LD_UAV_TYPED STORE_UAV_TYPED LD_RAW STORE_RAW
LD_STRUCTURED STORE_STRUCTURED ATOMIC_AND ATOMIC_OR ATOMIC_XOR ATOMIC_CMP_STORE ATOMIC_IADD
ATOMIC_IMAX ATOMIC_IMIN ATOMIC_UMAX ATOMIC_UMIN IMM_ATOMIC_ALLOC IMM_ATOMIC_CONSUME
IMM_ATOMIC_IADD IMM_ATOMIC_AND IMM_ATOMIC_OR IMM_ATOMIC_XOR IMM_ATOMIC_EXCH
IMM_ATOMIC_CMP_EXCH IMM_ATOMIC_IMAX IMM_ATOMIC_IMIN IMM_ATOMIC_UMAX IMM_ATOMIC_UMIN SYNC
DADD DMAX DMIN DMUL DEQ DGE DLT DNE DMOV DMOVC DTOF FTOD EVAL_SNAPPED EVAL_SAMPLE_INDEX
EVAL_CENTROID DCL_GS_INSTANCE_COUNT ABORT DEBUG_BREAK RESERVED_209 DDIV DFMA DRCP MSAD
DTOI DTOU ITOD UTOD""".split()

OP = {n: i for i, n in enumerate(OPCODES)}

OPERAND_PREFIX = {
    0: "r", 1: "v", 2: "o", 3: "x", 4: "l", 5: "d", 6: "s", 7: "t", 8: "cb", 9: "icb",
    10: "label", 11: "vPrim", 12: "oDepth", 13: "null", 14: "rasterizer", 15: "oMask",
    16: "m", 17: "fb", 18: "ft", 19: "fp", 20: "fi", 21: "fo", 22: "vOutputControlPointID",
    23: "vForkInstanceID", 24: "vJoinInstanceID", 25: "vicp", 26: "vocp", 27: "vpc",
    28: "vDomain", 29: "this", 30: "u", 31: "g", 32: "vThreadID", 33: "vThreadGroupID",
    34: "vThreadIDInGroup", 35: "vCoverage", 36: "vThreadIDInGroupFlattened",
    37: "vGSInstanceID", 38: "oDepthGE", 39: "oDepthLE", 40: "vCycleCounter",
    41: "oStencilRef", 42: "vInnerCoverage",
}
# Operand types that are referenced without a register number
NO_INDEX_TYPES = {11, 12, 13, 15, 22, 23, 24, 28, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42}

RES_DIM = {0: "unknown", 1: "buffer", 2: "texture1d", 3: "texture2d", 4: "texture2dms",
           5: "texture3d", 6: "texturecube", 7: "texture1darray", 8: "texture2darray",
           9: "texture2dmsarray", 10: "texturecubearray", 11: "raw_buffer",
           12: "structured_buffer"}
RES_HLSL = {1: "Buffer", 2: "Texture1D", 3: "Texture2D", 4: "Texture2DMS", 5: "Texture3D",
            6: "TextureCube", 7: "Texture1DArray", 8: "Texture2DArray", 9: "Texture2DMSArray",
            10: "TextureCubeArray", 11: "ByteAddressBuffer", 12: "StructuredBuffer"}
COORD_DIM = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 2, 8: 3, 9: 3, 10: 4}
OFFSET_DIM = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 1, 8: 2, 9: 2, 10: 3}
RET_TYPE = {1: "unorm", 2: "snorm", 3: "sint", 4: "uint", 5: "float", 6: "mixed",
            7: "double", 8: "continued", 9: "unused"}
RET_HLSL = {1: "unorm float", 2: "snorm float", 3: "int", 4: "uint", 5: "float",
            6: "float", 7: "double"}
SYSNAME = {0: "undefined", 1: "position", 2: "clip_distance", 3: "cull_distance",
           4: "rendertarget_array_index", 5: "viewport_array_index", 6: "vertex_id",
           7: "primitive_id", 8: "instance_id", 9: "is_front_face", 10: "sampleIndex",
           11: "finalQuadUeq0EdgeTessFactor", 12: "finalQuadVeq0EdgeTessFactor",
           13: "finalQuadUeq1EdgeTessFactor", 14: "finalQuadVeq1EdgeTessFactor",
           15: "finalQuadUInsideTessFactor", 16: "finalQuadVInsideTessFactor",
           17: "finalTriUeq0EdgeTessFactor", 18: "finalTriVeq0EdgeTessFactor",
           19: "finalTriWeq0EdgeTessFactor", 20: "finalTriInsideTessFactor",
           21: "finalLineDetailTessFactor", 22: "finalLineDensityTessFactor"}
SV_SEM = {1: "SV_Position", 2: "SV_ClipDistance", 3: "SV_CullDistance",
          4: "SV_RenderTargetArrayIndex", 5: "SV_ViewportArrayIndex", 6: "SV_VertexID",
          7: "SV_PrimitiveID", 8: "SV_InstanceID", 9: "SV_IsFrontFace", 10: "SV_SampleIndex"}
INTERP = {0: "", 1: "constant", 2: "linear", 3: "linear centroid", 4: "linear noperspective",
          5: "linear noperspective centroid", 6: "linear sample",
          7: "linear noperspective sample"}
INTERP_HLSL = {1: "nointerpolation ", 2: "", 3: "centroid ", 4: "noperspective ",
               5: "noperspective centroid ", 6: "sample ", 7: "noperspective sample "}
PROGRAM = {0: "ps", 1: "vs", 2: "gs", 3: "hs", 4: "ds", 5: "cs"}
PROGRAM_NAME = {0: "Pixel", 1: "Vertex", 2: "Geometry", 3: "Hull", 4: "Domain", 5: "Compute"}
COMP_TYPE = {0: "float", 1: "uint", 2: "int", 3: "float"}
SWZ = "xyzw"

GS_PRIM = {1: "point", 2: "line", 3: "triangle", 6: "lineadj", 7: "triangleadj"}
GS_TOPO = {1: "pointlist", 2: "linelist", 3: "linestrip", 4: "trianglelist",
           5: "trianglestrip", 10: "linelistadj", 11: "linestripadj",
           12: "trianglelistadj", 13: "trianglestripadj"}


class DXBCError(Exception):
    pass


# --------------------------------------------------------------------------
# Container
# --------------------------------------------------------------------------
class Signature:
    def __init__(self):
        self.elements = []  # dicts


def _parse_signature(data, fourcc):
    sig = Signature()
    count, _ = struct.unpack_from("<II", data, 0)
    stride = 24
    has_stream = fourcc in (b"OSG5", b"ISG1", b"OSG1", b"PSG1")
    if fourcc == b"OSG5":
        stride = 28
    elif fourcc in (b"ISG1", b"OSG1", b"PSG1"):
        stride = 32
    for i in range(count):
        o = 8 + i * stride
        stream = 0
        if has_stream:
            stream = struct.unpack_from("<I", data, o)[0]
            o += 4
        name_off, sem_idx, sv, ctype, reg = struct.unpack_from("<IIIII", data, o)
        mask, rw = data[o + 20], data[o + 21]
        end = data.index(b"\0", name_off)
        name = data[name_off:end].decode("latin-1")
        sig.elements.append({"name": name, "index": sem_idx, "sv": sv, "type": ctype,
                             "reg": reg, "mask": mask, "rw": rw, "stream": stream})
    return sig


class DXBC:
    def __init__(self, blob):
        if blob[:4] != b"DXBC":
            raise DXBCError("not a DXBC blob")
        self.blob = blob
        self.size, nchunks = struct.unpack_from("<II", blob, 24)
        offs = struct.unpack_from("<%dI" % nchunks, blob, 32)
        self.chunks = {}
        for o in offs:
            fourcc = blob[o:o + 4]
            ln = struct.unpack_from("<I", blob, o + 4)[0]
            self.chunks[fourcc] = blob[o + 8:o + 8 + ln]
        self.isgn = self.osgn = self.pcsg = None
        for k in (b"ISGN", b"ISG1"):
            if k in self.chunks:
                self.isgn = _parse_signature(self.chunks[k], k)
        for k in (b"OSGN", b"OSG5", b"OSG1"):
            if k in self.chunks:
                self.osgn = _parse_signature(self.chunks[k], k)
        for k in (b"PCSG", b"PSG1"):
            if k in self.chunks:
                self.pcsg = _parse_signature(self.chunks[k], k)
        code = self.chunks.get(b"SHEX") or self.chunks.get(b"SHDR")
        if code is None:
            raise DXBCError("no SHEX/SHDR chunk")
        self.program = Program(code)


# --------------------------------------------------------------------------
# Bytecode decoding
# --------------------------------------------------------------------------
class Operand:
    __slots__ = ("type", "ncomp", "sel_mode", "mask", "swizzle", "indices", "imm",
                 "modifier", "min_precision", "nonuniform")

    def __init__(self):
        self.type = 0
        self.ncomp = 0
        self.sel_mode = 0
        self.mask = 0xF
        self.swizzle = (0, 1, 2, 3)
        self.indices = []   # list of (imm or None, relative Operand or None)
        self.imm = None     # list of uint32 (or 64-bit pairs)
        self.modifier = 0
        self.min_precision = 0
        self.nonuniform = False

    # components this operand reads given dest mask
    def comps_for_mask(self, mask):
        out = []
        for i in range(4):
            if mask & (1 << i):
                out.append(self.swizzle[i])
        return out


class Instruction:
    __slots__ = ("opcode", "name", "length", "operands", "raw", "saturate", "test_nz",
                 "precise", "aoffimmi", "res_dim", "res_ret", "extra", "control", "offset")

    def __init__(self):
        self.operands = []
        self.saturate = False
        self.test_nz = False
        self.aoffimmi = None
        self.res_dim = None
        self.res_ret = None
        self.extra = {}


class Program:
    def __init__(self, code):
        ver, length = struct.unpack_from("<II", code, 0)
        self.type = (ver >> 16) & 0xFFFF
        self.major = (ver >> 4) & 0xF
        self.minor = ver & 0xF
        n = min(length, len(code) // 4)
        self.tokens = struct.unpack_from("<%dI" % n, code, 0)
        self.instructions = []
        self._decode()

    @property
    def profile(self):
        return "%s_%d_%d" % (PROGRAM.get(self.type, "??"), self.major, self.minor)

    def _decode(self):
        t = self.tokens
        pos = 2
        while pos < len(t):
            tok = t[pos]
            opc = tok & 0x7FF
            ins = Instruction()
            ins.opcode = opc
            ins.offset = pos
            ins.name = OPCODES[opc] if opc < len(OPCODES) else "OP_%d" % opc
            ins.control = (tok >> 11) & 0x1FFF
            if opc == OP["CUSTOMDATA"]:
                ln = t[pos + 1]
                ins.length = ln
                ins.extra["class"] = (tok >> 11) & 0x1FFFFF
                ins.raw = t[pos + 2:pos + ln]
                self.instructions.append(ins)
                pos += max(ln, 2)
                continue
            ln = (tok >> 24) & 0x7F
            if ln == 0:
                raise DXBCError("zero-length instruction at token %d" % pos)
            ins.length = ln
            end = pos + ln
            ins.saturate = bool(tok & (1 << 13))
            ins.test_nz = bool(tok & (1 << 18))
            ins.precise = (tok >> 19) & 0xF
            p = pos + 1
            ext = bool(tok & 0x80000000)
            while ext:
                et = t[p]
                p += 1
                ext = bool(et & 0x80000000)
                kind = et & 0x3F
                if kind == 1:
                    def s4(v):
                        return v - 16 if v & 8 else v
                    ins.aoffimmi = (s4((et >> 9) & 0xF), s4((et >> 13) & 0xF), s4((et >> 17) & 0xF))
                elif kind == 2:
                    ins.res_dim = (et >> 6) & 0x1F
                elif kind == 3:
                    ins.res_ret = tuple((et >> (6 + 4 * i)) & 0xF for i in range(4))
            self._decode_body(ins, p, end)
            self.instructions.append(ins)
            pos = end

    def _decode_body(self, ins, p, end):
        t = self.tokens
        o = ins.opcode
        name = ins.name
        if o == OP["DCL_GLOBAL_FLAGS"]:
            ins.extra["flags"] = ins.control
            return
        if o == OP["DCL_TEMPS"]:
            ins.extra["count"] = t[p]
            return
        if o == OP["DCL_INDEXABLE_TEMP"]:
            ins.extra["reg"], ins.extra["size"], ins.extra["comps"] = t[p], t[p + 1], t[p + 2]
            return
        if o in (OP["DCL_THREAD_GROUP"],):
            ins.extra["xyz"] = (t[p], t[p + 1], t[p + 2])
            return
        if o in (OP["DCL_MAX_OUTPUT_VERTEX_COUNT"], OP["DCL_GS_INSTANCE_COUNT"],
                 OP["DCL_HS_FORK_PHASE_INSTANCE_COUNT"], OP["DCL_HS_JOIN_PHASE_INSTANCE_COUNT"]):
            ins.extra["count"] = t[p]
            return
        if o == OP["DCL_HS_MAX_TESSFACTOR"]:
            ins.extra["value"] = struct.unpack("<f", struct.pack("<I", t[p]))[0]
            return
        if o in (OP["DCL_FUNCTION_BODY"],):
            ins.extra["index"] = t[p]
            return
        if o in (OP["DCL_FUNCTION_TABLE"], OP["DCL_INTERFACE"]):
            ins.extra["raw"] = t[p:end]
            return
        if name.startswith("DCL_") and o in (OP["DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY"],
                                             OP["DCL_GS_INPUT_PRIMITIVE"],
                                             OP["DCL_INPUT_CONTROL_POINT_COUNT"],
                                             OP["DCL_OUTPUT_CONTROL_POINT_COUNT"],
                                             OP["DCL_TESS_DOMAIN"], OP["DCL_TESS_PARTITIONING"],
                                             OP["DCL_TESS_OUTPUT_PRIMITIVE"]):
            return
        if o in (OP["HS_DECLS"], OP["HS_CONTROL_POINT_PHASE"], OP["HS_FORK_PHASE"],
                 OP["HS_JOIN_PHASE"]):
            return
        # operand-based
        if p >= end:
            return
        p = self._operand(ins, p)
        if o == OP["DCL_RESOURCE"]:
            if p < end:
                rt = t[p]
                ins.extra["ret"] = tuple((rt >> (4 * i)) & 0xF for i in range(4))
            ins.extra["dim"] = ins.control & 0x1F
            ins.extra["samples"] = (ins.control >> 5) & 0x7F
            return
        if o == OP["DCL_UAV_TYPED"]:
            rt = t[p] if p < end else 0
            ins.extra["ret"] = tuple((rt >> (4 * i)) & 0xF for i in range(4))
            ins.extra["dim"] = ins.control & 0x1F
            return
        if o in (OP["DCL_UAV_STRUCTURED"], OP["DCL_RESOURCE_STRUCTURED"]):
            ins.extra["stride"] = t[p]
            return
        if o == OP["DCL_TGSM_RAW"]:
            ins.extra["count"] = t[p]
            return
        if o == OP["DCL_TGSM_STRUCTURED"]:
            ins.extra["stride"], ins.extra["count"] = t[p], t[p + 1]
            return
        if o == OP["DCL_INDEX_RANGE"]:
            ins.extra["count"] = t[p]
            return
        if o in (OP["DCL_INPUT_SGV"], OP["DCL_INPUT_SIV"], OP["DCL_INPUT_PS_SGV"],
                 OP["DCL_INPUT_PS_SIV"], OP["DCL_OUTPUT_SGV"], OP["DCL_OUTPUT_SIV"]):
            ins.extra["sysname"] = t[p]
            return
        if o in (OP["DCL_STREAM"], OP["DCL_CONSTANT_BUFFER"], OP["DCL_SAMPLER"], OP["DCL_INPUT"],
                 OP["DCL_INPUT_PS"], OP["DCL_OUTPUT"], OP["DCL_UAV_RAW"], OP["DCL_RESOURCE_RAW"]):
            return
        while p < end:
            p = self._operand(ins, p)

    def _operand(self, ins, p):
        t = self.tokens
        tok = t[p]
        p += 1
        op = Operand()
        nc = tok & 3
        op.ncomp = {0: 0, 1: 1, 2: 4, 3: 4}[nc]
        if nc == 2:
            op.sel_mode = (tok >> 2) & 3
            if op.sel_mode == 0:
                op.mask = (tok >> 4) & 0xF
            elif op.sel_mode == 1:
                op.swizzle = tuple((tok >> (4 + 2 * i)) & 3 for i in range(4))
            else:
                c = (tok >> 4) & 3
                op.swizzle = (c, c, c, c)
        elif nc == 1:
            op.sel_mode = 2
            op.swizzle = (0, 0, 0, 0)
            op.mask = 1
        op.type = (tok >> 12) & 0xFF
        idim = (tok >> 20) & 3
        reps = [(tok >> (22 + 3 * i)) & 7 for i in range(3)]
        if tok & 0x80000000:
            et = t[p]
            p += 1
            if et & 0x3F == 1:
                op.modifier = (et >> 6) & 0xFF
                op.min_precision = (et >> 14) & 7
                op.nonuniform = bool((et >> 17) & 1)
        if op.type == 4:  # immediate32
            n = 1 if nc == 1 else 4
            op.imm = list(t[p:p + n])
            p += n
        elif op.type == 5:
            n = 2 if nc == 1 else 8
            op.imm = list(t[p:p + n])
            p += n
        for i in range(idim):
            rep = reps[i]
            imm = None
            rel = None
            if rep in (0, 3):
                imm = t[p]
                p += 1
            elif rep in (1, 4):
                imm = t[p] | (t[p + 1] << 32)
                p += 2
            if rep in (2, 3, 4):
                sub = Instruction()
                p = self._operand(sub, p)
                rel = sub.operands[0]
            op.indices.append((imm, rel))
        ins.operands.append(op)
        return p


# --------------------------------------------------------------------------
# Number formatting
# --------------------------------------------------------------------------
def u2f(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def fmt_float(u):
    u &= 0xFFFFFFFF
    exp = (u >> 23) & 0xFF
    if exp == 0xFF or (exp == 0 and (u & 0x7FFFFF)):
        return "asfloat(0x%08x)" % u
    f = u2f(u)
    for prec in range(6, 10):
        s = "%.*g" % (prec, f)
        if struct.unpack("<I", struct.pack("<f", float(s)))[0] == u:
            break
    if "e" in s:
        mant, e = s.split("e")
        if "." not in mant:
            mant += ".0"
        s = mant + "e" + str(int(e))
    elif "." not in s and "inf" not in s and "nan" not in s:
        s += ".0"
    return s


def fmt_int(u):
    u &= 0xFFFFFFFF
    v = u - (1 << 32) if u & 0x80000000 else u
    if -65536 <= v <= 65536:
        return str(v)
    return "0x%08x" % u


def fmt_uint(u):
    u &= 0xFFFFFFFF
    if u <= 65536:
        return "%du" % u
    return "0x%08xu" % u


def fmt_imm_asm(u):
    """fxc style: decide int vs float by the bit pattern."""
    u &= 0xFFFFFFFF
    exp = (u >> 23) & 0xFF
    if u == 0:
        return "0"
    if exp == 0 or exp == 0xFF or (u & 0xFFFF0000) == 0xFFFF0000:
        return fmt_int(u)
    return fmt_float(u)


# --------------------------------------------------------------------------
# Assembly printer
# --------------------------------------------------------------------------
def _mask_str(m):
    return "".join(SWZ[i] for i in range(4) if m & (1 << i))


def operand_asm(op, is_dest=False):
    pre = OPERAND_PREFIX.get(op.type, "?%d" % op.type)
    if op.type == 4:
        s = "l(%s)" % ", ".join(fmt_imm_asm(v) for v in op.imm)
    elif op.type == 5:
        s = "d(%s)" % ", ".join("0x%08x" % v for v in op.imm)
    else:
        s = pre
        if op.type not in NO_INDEX_TYPES:
            for k, (imm, rel) in enumerate(op.indices):
                if rel is not None:
                    inner = operand_asm(rel)
                    if imm:
                        inner = "%s + %d" % (inner, imm)
                    s += "[%s]" % inner
                elif k == 0 and op.type in (0, 1, 2, 6, 7, 30, 31, 16, 10, 17, 18) and len(op.indices) == 1:
                    s += "%d" % imm
                elif k == 0 and op.type in (3, 8, 9, 25, 26, 27) and len(op.indices) >= 1 and op.type != 9:
                    s += "%d" % imm if k == 0 and op.type in (3, 8) else "[%d]" % imm
                else:
                    s += "[%d]" % imm
        if op.ncomp == 4:
            if op.sel_mode == 0:
                if op.mask != 0xF or is_dest:
                    s += "." + _mask_str(op.mask)
            elif op.sel_mode == 1:
                sw = "".join(SWZ[c] for c in op.swizzle)
                if sw != "xyzw":
                    s += "." + sw
            else:
                s += "." + SWZ[op.swizzle[0]]
    if op.modifier & 2:
        s = "|%s|" % s
    if op.modifier & 1:
        s = "-" + s
    return s


def instruction_asm(ins):
    n = ins.name.lower()
    o = ins.opcode
    if o == OP["CUSTOMDATA"]:
        cls = ins.extra.get("class")
        if cls == 3:
            vals = ins.raw
            rows = []
            for i in range(0, len(vals), 4):
                rows.append("  { %s }" % ", ".join(fmt_imm_asm(v) for v in vals[i:i + 4]))
            return "dcl_immediateConstantBuffer {\n%s }" % ",\n".join(rows)
        return "customdata (class %s, %d dwords)" % (cls, len(ins.raw))
    if o == OP["DCL_GLOBAL_FLAGS"]:
        f = ins.extra["flags"]
        names = []
        flagmap = [(1, "refactoringAllowed"), (2, "enableDoublePrecisionFloatOps"),
                   (4, "forceEarlyDepthStencil"), (8, "enableRawAndStructuredBuffers"),
                   (16, "skipOptimization"), (32, "enableMinimumPrecision"),
                   (64, "enable11_1DoubleExtensions"), (128, "enable11_1ShaderExtensions")]
        for b, nm in flagmap:
            if f & b:
                names.append(nm)
        return "dcl_globalFlags " + " | ".join(names or ["0"])
    if o == OP["DCL_TEMPS"]:
        return "dcl_temps %d" % ins.extra["count"]
    if o == OP["DCL_INDEXABLE_TEMP"]:
        return "dcl_indexableTemp x%d[%d], %d" % (ins.extra["reg"], ins.extra["size"], ins.extra["comps"])
    if o == OP["DCL_THREAD_GROUP"]:
        return "dcl_thread_group %d, %d, %d" % ins.extra["xyz"]
    if o == OP["DCL_CONSTANT_BUFFER"]:
        op = ins.operands[0]
        acc = "dynamicIndexed" if ins.control & 1 else "immediateIndexed"
        return "dcl_constantbuffer CB%d[%d], %s" % (op.indices[0][0], op.indices[1][0], acc)
    if o == OP["DCL_SAMPLER"]:
        mode = {0: "mode_default", 1: "mode_comparison", 2: "mode_mono"}.get(ins.control & 0xF, "")
        return "dcl_sampler %s, %s" % (operand_asm(ins.operands[0]), mode)
    if o == OP["DCL_RESOURCE"]:
        dim = ins.extra["dim"]
        ret = ins.extra.get("ret", (5, 5, 5, 5))
        d = RES_DIM.get(dim, "?")
        if dim in (4, 9) and ins.extra["samples"]:
            d += "(%d)" % ins.extra["samples"]
        return "dcl_resource_%s (%s) %s" % (d, ",".join(RET_TYPE.get(r, "?") for r in ret),
                                           operand_asm(ins.operands[0]))
    if o == OP["DCL_UAV_TYPED"]:
        ret = ins.extra["ret"]
        return "dcl_uav_typed_%s (%s) %s" % (RES_DIM.get(ins.extra["dim"], "?"),
                                             ",".join(RET_TYPE.get(r, "?") for r in ret),
                                             operand_asm(ins.operands[0]))
    if o in (OP["DCL_UAV_STRUCTURED"], OP["DCL_RESOURCE_STRUCTURED"]):
        return "%s %s, %d" % (n, operand_asm(ins.operands[0]), ins.extra["stride"])
    if o == OP["DCL_TGSM_RAW"]:
        return "dcl_tgsm_raw %s, %d" % (operand_asm(ins.operands[0]), ins.extra["count"])
    if o == OP["DCL_TGSM_STRUCTURED"]:
        return "dcl_tgsm_structured %s, %d, %d" % (operand_asm(ins.operands[0]),
                                                   ins.extra["stride"], ins.extra["count"])
    if o == OP["DCL_INDEX_RANGE"]:
        return "dcl_indexrange %s %d" % (operand_asm(ins.operands[0], True), ins.extra["count"])
    if o in (OP["DCL_INPUT_PS"], OP["DCL_INPUT_PS_SIV"], OP["DCL_INPUT_PS_SGV"]):
        s = "%s %s %s" % (n, INTERP.get(ins.control & 0xF, ""), operand_asm(ins.operands[0], True))
        if "sysname" in ins.extra:
            s += ", " + SYSNAME.get(ins.extra["sysname"], str(ins.extra["sysname"]))
        return s.replace("  ", " ")
    if "sysname" in ins.extra:
        return "%s %s, %s" % (n, operand_asm(ins.operands[0], True),
                              SYSNAME.get(ins.extra["sysname"], str(ins.extra["sysname"])))
    if o == OP["DCL_GS_INPUT_PRIMITIVE"]:
        return "dcl_inputprimitive %s" % GS_PRIM.get((ins.control >> 0) & 0x3F, ins.control)
    if o == OP["DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY"]:
        return "dcl_outputtopology %s" % GS_TOPO.get(ins.control & 0x3F, ins.control)
    if o == OP["DCL_MAX_OUTPUT_VERTEX_COUNT"]:
        return "dcl_maxout %d" % ins.extra["count"]
    if o == OP["DCL_GS_INSTANCE_COUNT"]:
        return "dcl_gsinstances %d" % ins.extra["count"]
    if o == OP["DCL_INPUT_CONTROL_POINT_COUNT"]:
        return "dcl_input_control_point_count %d" % (ins.control & 0x3F)
    if o == OP["DCL_OUTPUT_CONTROL_POINT_COUNT"]:
        return "dcl_output_control_point_count %d" % (ins.control & 0x3F)
    if o == OP["DCL_TESS_DOMAIN"]:
        return "dcl_tessellator_domain %s" % {1: "domain_isoline", 2: "domain_tri", 3: "domain_quad"}.get(ins.control & 3, "?")
    if o == OP["DCL_TESS_PARTITIONING"]:
        return "dcl_tessellator_partitioning %s" % {1: "partitioning_integer", 2: "partitioning_pow2", 3: "partitioning_fractional_odd", 4: "partitioning_fractional_even"}.get(ins.control & 7, "?")
    if o == OP["DCL_TESS_OUTPUT_PRIMITIVE"]:
        return "dcl_tessellator_output_primitive %s" % {1: "output_point", 2: "output_line", 3: "output_triangle_cw", 4: "output_triangle_ccw"}.get(ins.control & 7, "?")
    if o == OP["DCL_HS_MAX_TESSFACTOR"]:
        return "dcl_hs_max_tessfactor l(%g)" % ins.extra["value"]
    if o in (OP["DCL_HS_FORK_PHASE_INSTANCE_COUNT"], OP["DCL_HS_JOIN_PHASE_INSTANCE_COUNT"]):
        return "%s %d" % (n, ins.extra["count"])
    if o == OP["DCL_FUNCTION_BODY"]:
        return "dcl_function_body fb%d" % ins.extra["index"]
    if o == OP["SYNC"]:
        f = ins.control
        parts = []
        if f & 1:
            parts.append("_t")
        if f & 2:
            parts.append("_g")
        if f & 4:
            parts.append("_ugroup")
        if f & 8:
            parts.append("_uglobal")
        return "sync" + "".join(parts)
    # regular instruction
    if o in (OP["IF"], OP["BREAKC"], OP["CONTINUEC"], OP["RETC"], OP["DISCARD"], OP["CALLC"]):
        n += "_nz" if ins.test_nz else "_z"
    if o == OP["RESINFO"]:
        n += {0: "", 1: "_rcpFloat", 2: "_uint"}.get(ins.control & 3, "")
    if o == OP["SAMPLE_INFO"] and ins.control & 1:
        n += "_uint"
    if ins.saturate:
        n += "_sat"
    if ins.aoffimmi and any(ins.aoffimmi):
        n += "_aoffimmi(%d,%d,%d)" % ins.aoffimmi
    if ins.res_dim:
        n += "_indexable(%s)" % RES_DIM.get(ins.res_dim, "?")
        if ins.res_ret:
            n += "(%s)" % ",".join(RET_TYPE.get(r, "?") for r in ins.res_ret)
    if not ins.operands:
        return n
    return n + " " + ", ".join(operand_asm(op, i == 0 and _has_dest(ins)) for i, op in enumerate(ins.operands))


NO_DEST = {"IF", "BREAKC", "CONTINUEC", "RETC", "DISCARD", "CALLC", "CALL", "SWITCH", "CASE",
           "LABEL", "STORE_UAV_TYPED", "STORE_RAW", "STORE_STRUCTURED", "EMIT_STREAM",
           "CUT_STREAM", "EMITTHENCUT_STREAM", "ATOMIC_AND", "ATOMIC_OR", "ATOMIC_XOR",
           "ATOMIC_CMP_STORE", "ATOMIC_IADD", "ATOMIC_IMAX", "ATOMIC_IMIN", "ATOMIC_UMAX",
           "ATOMIC_UMIN", "INTERFACE_CALL"}


def _has_dest(ins):
    return ins.name not in NO_DEST and not ins.name.startswith("DCL_")


def disassemble(dx, header_comment=None):
    prog = dx.program
    out = []
    if header_comment:
        for line in header_comment.splitlines():
            out.append("// " + line)
        out.append("//")
    for title, sig in (("Input signature", dx.isgn), ("Output signature", dx.osgn),
                       ("Patch constant signature", dx.pcsg)):
        if sig is None:
            continue
        out.append("// " + title + ":")
        out.append("//")
        out.append("// Name                 Index   Mask Register SysValue  Format   Used")
        out.append("// -------------------- ----- ------ -------- -------- ------- ------")
        for e in sig.elements:
            out.append("// %-20s %5d   %-4s %8d %8s %7s   %-4s" % (
                e["name"], e["index"], _mask_pretty(e["mask"]), e["reg"],
                {0: "NONE"}.get(e["sv"], SYSNAME.get(e["sv"], str(e["sv"])).upper()[:8]),
                COMP_TYPE.get(e["type"], "?"), _mask_pretty(e["rw"])))
        out.append("//")
    out.append(prog.profile)
    depth = 0
    for ins in prog.instructions:
        nm = ins.name
        if nm in ("ENDIF", "ENDLOOP", "ENDSWITCH", "ELSE", "CASE", "DEFAULT"):
            depth = max(0, depth - 1)
        txt = instruction_asm(ins)
        ind = "  " * depth
        out.append("\n".join(ind + l for l in txt.split("\n")))
        if nm in ("IF", "LOOP", "SWITCH", "ELSE", "CASE", "DEFAULT"):
            depth += 1
    out.append("// Approximately %d instruction slots used" % sum(
        1 for i in prog.instructions if not i.name.startswith("DCL_") and i.opcode != OP["CUSTOMDATA"]))
    return "\n".join(out) + "\n"


def _mask_pretty(m):
    return "".join(SWZ[i] if m & (1 << i) else " " for i in range(4))


# --------------------------------------------------------------------------
# HLSL decompiler
# --------------------------------------------------------------------------
FLOAT, INT, UINT = "f", "i", "u"

FLOAT_BIN = {"ADD": "+", "MUL": "*", "DIV": "/"}
FLOAT_FUNC1 = {"FRC": "frac", "RSQ": "rsqrt", "SQRT": "sqrt", "EXP": "exp2", "LOG": "log2",
               "RCP": "rcp", "ROUND_NE": "round", "ROUND_NI": "floor", "ROUND_PI": "ceil",
               "ROUND_Z": "trunc", "DERIV_RTX": "ddx", "DERIV_RTY": "ddy",
               "DERIV_RTX_COARSE": "ddx_coarse", "DERIV_RTX_FINE": "ddx_fine",
               "DERIV_RTY_COARSE": "ddy_coarse", "DERIV_RTY_FINE": "ddy_fine"}
FLOAT_FUNC2 = {"MIN": "min", "MAX": "max"}
FLOAT_CMP = {"EQ": "==", "NE": "!=", "LT": "<", "GE": ">="}
INT_BIN = {"IADD": ("+", INT), "IMUL": ("*", INT), "ISHL": ("<<", INT), "ISHR": (">>", INT),
           "USHR": (">>", UINT), "AND": ("&", UINT), "OR": ("|", UINT), "XOR": ("^", UINT),
           "UMUL": ("*", UINT), "UDIV": ("/", UINT)}
INT_FUNC2 = {"IMAX": ("max", INT), "IMIN": ("min", INT), "UMAX": ("max", UINT),
             "UMIN": ("min", UINT)}
INT_CMP = {"IEQ": ("==", INT), "INE": ("!=", INT), "ILT": ("<", INT), "IGE": (">=", INT),
           "ULT": ("<", UINT), "UGE": (">=", UINT)}


class NameProvider:
    """Hooks the caller uses to give registers meaningful names."""

    def cbuffer_name(self, slot):
        return "cb%d" % slot

    def cbuffer_comment(self, slot, index):
        return None

    def resource_name(self, slot):
        return "t%d" % slot

    def resource_comment(self, slot):
        return None

    def sampler_name(self, slot):
        return "s%d" % slot

    def sampler_comment(self, slot):
        return None

    def uav_name(self, slot):
        return "u%d" % slot


class Decompiler:
    def __init__(self, dx, names=None):
        self.dx = dx
        self.prog = dx.program
        self.names = names or NameProvider()
        self.resources = {}   # slot -> (dim, ret)
        self.uavs = {}
        self.samplers = {}
        self.cbuffers = {}    # slot -> size
        self.temps = 0
        self.itemps = {}
        self.icb = None
        self.tgsm = {}
        self.input_types = {}
        self.output_types = {}
        self.cb_used = {}     # slot -> set(indices)
        self.lines = []
        self.indent = 1

    # -- type helpers -------------------------------------------------------
    def _reg_basetype(self, op):
        """Native type of a register as declared in HLSL (f/i/u)."""
        if op.type == 1:
            return self.input_types.get(op.indices[0][0] if op.indices else 0, FLOAT)
        if op.type == 2:
            return self.output_types.get(op.indices[0][0] if op.indices else 0, FLOAT)
        if op.type in (32, 33, 34, 36, 37, 11, 22, 23, 24, 35, 42):
            return UINT
        if op.type == 9:
            return UINT
        if op.type == 31:
            return UINT
        return FLOAT

    def _index(self, imm, rel):
        if rel is None:
            return str(imm)
        r = self.src(rel, INT, 1)
        if imm:
            return "%s + %d" % (r, imm)
        return r

    def _reg_name(self, op):
        t = op.type
        pre = OPERAND_PREFIX.get(t, "?")
        if t == 8:  # cb
            slot = op.indices[0][0]
            imm, rel = op.indices[1]
            self.cb_used.setdefault(slot, set())
            if rel is None:
                self.cb_used[slot].add(imm)
            return "%s[%s]" % (self.names.cbuffer_name(slot), self._index(imm, rel))
        if t == 9:
            imm, rel = op.indices[0]
            return "icb[%s]" % self._index(imm, rel)
        if t == 3:
            reg = op.indices[0][0]
            imm, rel = op.indices[1]
            return "x%d[%s]" % (reg, self._index(imm, rel))
        if t in (25, 26):  # control points: vicp[cp][reg]
            a = self._index(*op.indices[0])
            b = self._index(*op.indices[1])
            return "%s[%s][%s]" % (pre, a, b)
        if t in NO_INDEX_TYPES:
            return pre
        if t == 1 and len(op.indices) == 2:  # GS input v[vertex][reg]
            a = self._index(*op.indices[0])
            b = self._index(*op.indices[1])
            return "v%s[%s]" % (b, a) if op.indices[1][1] is None else "v[%s][%s]" % (a, b)
        imm, rel = op.indices[0]
        if rel is not None:
            return "%s[%s]" % (pre, self._index(imm, rel))
        if t == 7:
            return self.names.resource_name(imm)
        if t == 6:
            return self.names.sampler_name(imm)
        if t == 30:
            return self.names.uav_name(imm)
        return "%s%d" % (pre, imm)

    def _sw(self, comps):
        return "".join(SWZ[c] for c in comps)

    def src(self, op, want, n, comps=None, mask=None):
        """Render a source operand as an expression of type `want` with n comps.
        comps: explicit list of component indices to select (after swizzle)."""
        if comps is None:
            if mask is not None:
                comps = op.comps_for_mask(mask)
            else:
                comps = list(op.swizzle[:n]) if op.sel_mode != 2 else [op.swizzle[0]] * n
        if op.ncomp == 1 and op.type != 4:
            comps = [0] * len(comps)
        n = len(comps)
        if op.type == 4:
            vals = op.imm
            if len(vals) == 1:
                sel = [vals[0]] * n
            else:
                sel = [vals[c] for c in comps]
            if want == FLOAT:
                parts = [fmt_float(v) for v in sel]
                tname = "float"
            elif want == INT:
                parts = [fmt_int(v) for v in sel]
                tname = "int"
            else:
                parts = [fmt_uint(v) for v in sel]
                tname = "uint"
            if n == 1:
                s = parts[0]
            elif len(set(parts)) == 1:
                s = "%s%d(%s)" % (tname, n, ", ".join(parts))
            else:
                s = "%s%d(%s)" % (tname, n, ", ".join(parts))
            return self._mod(s, op, want)
        base = self._reg_name(op)
        if op.ncomp == 0 or op.type in NO_INDEX_TYPES and op.ncomp == 1:
            s = base
        else:
            s = base + "." + self._sw(comps)
        native = self._reg_basetype(op)
        if native != want:
            s = {FLOAT: "asfloat", INT: "asint", UINT: "asuint"}[want] + "(%s)" % s
        return self._mod(s, op, want)

    def _mod(self, s, op, want):
        m = op.modifier
        if m & 2:
            s = "abs(%s)" % s
        if m & 1:
            if want == UINT:
                s = "-(int)(%s)" % s
            else:
                s = "-%s" % s
        return s

    def dest(self, op):
        """Return (lhs string, mask, ncomps, native type)."""
        if op.type == 13:
            return None, 0, 0, FLOAT
        base = self._reg_name(op)
        mask = op.mask if op.ncomp == 4 else 1
        n = bin(mask).count("1")
        native = self._reg_basetype(op)
        if op.ncomp == 4 and op.type not in (12, 15, 38, 39, 41):
            base += "." + _mask_str(mask)
        return base, mask, n, native

    def emit(self, s):
        ann = getattr(self.names, "annotate", None)
        if ann is not None:
            c = ann(s)
            if c:
                s = "%s  // %s" % (s, c)
        self.lines.append("  " * self.indent + s)

    def assign(self, op, expr, etype, sat=False):
        lhs, mask, n, native = self.dest(op)
        if lhs is None:
            return
        if sat:
            if etype != FLOAT:
                expr = "asfloat(%s)" % expr
                etype = FLOAT
            expr = "saturate(%s)" % expr
        if etype != native:
            expr = {FLOAT: "asfloat", INT: "asint", UINT: "asuint"}[native] + "(%s)" % expr
        self.emit("%s = %s;" % (lhs, expr))

    # -- declarations -------------------------------------------------------
    def _collect(self):
        for ins in self.prog.instructions:
            nm = ins.name
            if nm == "DCL_TEMPS":
                self.temps = ins.extra["count"]
            elif nm == "DCL_INDEXABLE_TEMP":
                self.itemps[ins.extra["reg"]] = (ins.extra["size"], ins.extra["comps"])
            elif nm == "DCL_RESOURCE":
                op = ins.operands[0]
                self.resources[op.indices[0][0]] = ("tex", ins.extra["dim"], ins.extra.get("ret", (5,) * 4), ins.extra.get("samples", 0))
            elif nm == "DCL_RESOURCE_RAW":
                self.resources[ins.operands[0].indices[0][0]] = ("raw", 11, None, 0)
            elif nm == "DCL_RESOURCE_STRUCTURED":
                self.resources[ins.operands[0].indices[0][0]] = ("struct", 12, ins.extra["stride"], 0)
            elif nm == "DCL_UAV_TYPED":
                self.uavs[ins.operands[0].indices[0][0]] = ("tex", ins.extra["dim"], ins.extra["ret"], ins.control)
            elif nm == "DCL_UAV_RAW":
                self.uavs[ins.operands[0].indices[0][0]] = ("raw", 11, None, ins.control)
            elif nm == "DCL_UAV_STRUCTURED":
                self.uavs[ins.operands[0].indices[0][0]] = ("struct", 12, ins.extra["stride"], ins.control)
            elif nm == "DCL_SAMPLER":
                self.samplers[ins.operands[0].indices[0][0]] = ins.control & 0xF
            elif nm == "DCL_CONSTANT_BUFFER":
                op = ins.operands[0]
                self.cbuffers[op.indices[0][0]] = op.indices[1][0]
            elif nm == "DCL_TGSM_RAW":
                self.tgsm[ins.operands[0].indices[0][0]] = ("raw", ins.extra["count"], 4)
            elif nm == "DCL_TGSM_STRUCTURED":
                self.tgsm[ins.operands[0].indices[0][0]] = ("struct", ins.extra["count"], ins.extra["stride"])
            elif ins.opcode == OP["CUSTOMDATA"] and ins.extra.get("class") == 3:
                self.icb = ins.raw
        for sig, store in ((self.dx.isgn, self.input_types), (self.dx.osgn, self.output_types)):
            if sig is None:
                continue
            for e in sig.elements:
                store[e["reg"]] = {1: UINT, 2: INT}.get(e["type"], FLOAT)

    def _plan_signature(self):
        """Build parameter list plus prologue/epilogue for packed registers."""
        prog = self.prog
        interp = {}
        sysvals_in = []
        for ins in prog.instructions:
            if ins.name in ("DCL_INPUT_PS", "DCL_INPUT_PS_SIV", "DCL_INPUT_PS_SGV"):
                op = ins.operands[0]
                if op.indices:
                    interp[op.indices[-1][0]] = ins.control & 0xF
            if ins.name in ("DCL_INPUT", "DCL_INPUT_SGV", "DCL_INPUT_SIV") and ins.operands:
                op = ins.operands[0]
                if op.type in NO_INDEX_TYPES:
                    sysvals_in.append(op.type)
        tname = {FLOAT: "float", INT: "int", UINT: "uint"}
        params, prologue, epilogue, locals_ = [], [], [], []
        gs = prog.type == 2

        def group(sig):
            regs = {}
            if sig:
                for e in sig.elements:
                    if e["name"].upper() in ("SV_DEPTH", "SV_DEPTHGREATEREQUAL", "SV_DEPTHLESSEQUAL", "SV_COVERAGE", "SV_STENCILREF") and e["reg"] == 0xFFFFFFFF:
                        regs.setdefault(("special", e["name"]), []).append(e)
                        continue
                    regs.setdefault(e["reg"], []).append(e)
            return regs

        def comps_of(mask):
            return [i for i in range(4) if mask & (1 << i)]

        for direction, sig, types, prefix in (("in", self.dx.isgn, self.input_types, "v"),
                                              ("out", self.dx.osgn, self.output_types, "o")):
            regs = group(sig)
            for reg in sorted(regs, key=lambda k: (isinstance(k, tuple), k if not isinstance(k, tuple) else 0)):
                els = regs[reg]
                if isinstance(reg, tuple):
                    e = els[0]
                    up = e["name"].upper()
                    if up == "SV_COVERAGE":
                        params.append(("out", "uint oMask", "SV_Coverage"))
                    elif up == "SV_STENCILREF":
                        params.append(("out", "uint oStencilRef", "SV_StencilRef"))
                    else:
                        params.append(("out", "float %s" % {"SV_DEPTH": "oDepth", "SV_DEPTHGREATEREQUAL": "oDepthGE", "SV_DEPTHLESSEQUAL": "oDepthLE"}[up], e["name"]))
                    continue
                base_t = types.get(reg, FLOAT)
                pre = INTERP_HLSL.get(interp.get(reg, 0), "") if (prog.type == 0 and direction == "in") else ""
                arr = "[%d]" % self._gs_in_count() if (gs and direction == "in") else ""
                e0 = els[0]
                c0 = comps_of(e0["mask"])
                simple = len(els) == 1 and c0 == list(range(len(c0)))
                if simple and e0["sv"] == 9 and direction == "in":
                    params.append(("in", "bool vIsFrontFace%d" % reg, "SV_IsFrontFace"))
                    locals_.append("%s4 %s%d = 0;" % (tname[base_t], prefix, reg))
                    prologue.append("%s%d.x = vIsFrontFace%d ? 0xffffffff : 0;" % (prefix, reg, reg) if base_t != FLOAT
                                    else "%s%d.x = asfloat(vIsFrontFace%d ? 0xffffffff : 0);" % (prefix, reg, reg))
                    continue
                if simple and not arr:
                    w = len(c0)
                    params.append((direction, "%s%s%s %s%d" % (pre, tname[_elem_type(e0)], w if w > 1 else "", prefix, reg),
                                   _semantic(e0, prog.type, direction == "out")))
                    if w < 4:
                        self._narrow[(prefix, reg)] = w
                    continue
                # packed / offset register -> local float4 + split params
                if direction == "in" and arr:
                    locals_.append("%s4 %s%d%s;" % (tname[base_t], prefix, reg, arr))
                else:
                    locals_.append("%s4 %s%d = 0;" % (tname[base_t], prefix, reg))
                for e in els:
                    cs = comps_of(e["mask"])
                    w = len(cs)
                    pname = "%s%d_%s%d" % (prefix, reg, re.sub(r"\W", "_", e["name"]), e["index"])
                    et = tname[_elem_type(e)]
                    params.append((direction, "%s%s%s %s%s" % (pre, et, w if w > 1 else "", pname, arr),
                                   _semantic(e, prog.type, direction == "out")))
                    sw = "".join(SWZ[c] for c in cs)
                    if direction == "in":
                        if arr:
                            prologue.append("for (int i_%s = 0; i_%s < %d; i_%s++) %s%d[i_%s].%s = %s[i_%s];" % (
                                pname, pname, self._gs_in_count(), pname, prefix, reg, pname, sw, pname, pname))
                        else:
                            prologue.append("%s%d.%s = %s;" % (prefix, reg, sw, pname))
                    else:
                        epilogue.append("%s = %s%d.%s;" % (pname, prefix, reg, sw))
        extra_in = {11: ("uint", "vPrim", "SV_PrimitiveID"), 32: ("uint3", "vThreadID", "SV_DispatchThreadID"),
                    33: ("uint3", "vThreadGroupID", "SV_GroupID"),
                    34: ("uint3", "vThreadIDInGroup", "SV_GroupThreadID"),
                    36: ("uint", "vThreadIDInGroupFlattened", "SV_GroupIndex"),
                    37: ("uint", "vGSInstanceID", "SV_GSInstanceID"),
                    35: ("uint", "vCoverage", "SV_Coverage"),
                    22: ("uint", "vOutputControlPointID", "SV_OutputControlPointID"),
                    28: ("float3", "vDomain", "SV_DomainLocation")}
        for t in sysvals_in:
            if t in extra_in:
                a, b, c = extra_in[t]
                params.insert(0, ("in", "%s %s" % (a, b), c))
        return params, prologue, epilogue, locals_

    def _gs_in_count(self):
        for ins in self.prog.instructions:
            if ins.name == "DCL_GS_INPUT_PRIMITIVE":
                return {1: 1, 2: 2, 3: 3, 6: 4, 7: 6}.get(ins.control & 0x3F, 3)
        return 3

    def decompile(self, header_comment=None):
        self._collect()
        prog = self.prog
        self._narrow = {}
        params, prologue, self.epilogue, locals_ = self._plan_signature()
        body_start = len(self.lines)
        self.indent = 1
        for ins in prog.instructions:
            if ins.name.startswith("DCL_") or ins.opcode == OP["CUSTOMDATA"]:
                continue
            try:
                self._translate(ins)
            except Exception as e:  # never die on a single instruction
                self.emit("// [decompiler] %s  ->  %s" % (instruction_asm(ins), e))
        body = self.lines[body_start:]

        out = []
        if header_comment:
            out += ["// " + l for l in header_comment.splitlines()]
            out.append("")
        # constant buffers
        for slot in sorted(self.cbuffers):
            size = self.cbuffers[slot]
            cname = self.names.cbuffer_name(slot)
            out.append("cbuffer %s_CB : register(b%d)" % (cname, slot))
            out.append("{")
            out.append("  float4 %s[%d];" % (cname, max(size, 1)))
            used = sorted(self.cb_used.get(slot, ()))
            for idx in used:
                c = self.names.cbuffer_comment(slot, idx)
                if c:
                    out.append("  //   %s[%d] = %s" % (cname, idx, c))
            out.append("}")
            out.append("")
        for slot in sorted(self.samplers):
            mode = self.samplers[slot]
            typ = "SamplerComparisonState" if mode == 1 else "SamplerState"
            c = self.names.sampler_comment(slot)
            out.append("%s %s : register(s%d);%s" % (typ, self.names.sampler_name(slot), slot,
                                                     "  // " + c if c else ""))
        for slot in sorted(self.resources):
            kind, dim, ret, samples = self.resources[slot]
            c = self.names.resource_comment(slot)
            nm = self.names.resource_name(slot)
            if kind == "raw":
                decl = "ByteAddressBuffer %s" % nm
            elif kind == "struct":
                decl = "StructuredBuffer<uint%s> %s /* stride %d */" % ("", nm, ret)
                decl = "StructuredBuffer<Struct%d> %s" % (slot, nm)
                out.append("struct Struct%d { uint data[%d]; };" % (slot, max(ret // 4, 1)))
            else:
                rt = RET_HLSL.get(ret[0], "float")
                base = RES_HLSL.get(dim, "Texture2D")
                if dim in (4, 9) and samples:
                    decl = "%s<%s4, %d> %s" % (base, rt, samples, nm)
                else:
                    decl = "%s<%s4> %s" % (base, rt, nm)
            out.append("%s : register(t%d);%s" % (decl, slot, "  // " + c if c else ""))
        for slot in sorted(self.uavs):
            kind, dim, ret, ctl = self.uavs[slot]
            pre = "globallycoherent " if ctl & 0x10000 >> 11 and False else ""
            nm = self.names.uav_name(slot)
            if kind == "raw":
                decl = "RWByteAddressBuffer %s" % nm
            elif kind == "struct":
                out.append("struct UStruct%d { uint data[%d]; };" % (slot, max(ret // 4, 1)))
                decl = "RWStructuredBuffer<UStruct%d> %s" % (slot, nm)
            else:
                rt = RET_HLSL.get(ret[0], "float")
                base = "RW" + RES_HLSL.get(dim, "Texture2D")
                decl = "%s<%s4> %s" % (base, rt, nm)
            out.append("%s%s : register(u%d);" % (pre, decl, slot))
        for slot, (kind, count, stride) in sorted(self.tgsm.items()):
            if kind == "raw":
                out.append("groupshared uint g%d[%d];" % (slot, max(count // 4, 1)))
            else:
                out.append("groupshared uint g%d[%d][%d];" % (slot, count, max(stride // 4, 1)))
        if self.icb is not None:
            rows = []
            for i in range(0, len(self.icb), 4):
                rows.append("  { %s }" % ", ".join("0x%08x" % v for v in self.icb[i:i + 4]))
            out.append("static const uint4 icb[%d] = {\n%s };" % ((len(self.icb) + 3) // 4, ",\n".join(rows)))
        if self.samplers or self.resources or self.uavs or self.icb is not None or self.tgsm:
            out.append("")

        attrs = []
        for ins in prog.instructions:
            if ins.name == "DCL_THREAD_GROUP":
                attrs.append("[numthreads(%d, %d, %d)]" % ins.extra["xyz"])
            if ins.name == "DCL_MAX_OUTPUT_VERTEX_COUNT":
                attrs.append("[maxvertexcount(%d)]" % ins.extra["count"])
            if ins.name == "DCL_GLOBAL_FLAGS" and ins.extra["flags"] & 4:
                attrs.append("[earlydepthstencil]")
        out += attrs
        out.append("void main(")
        plines = []
        for direction, decl, sem in params:
            pre = "out " if direction == "out" else ""
            plines.append("  %s%s : %s" % (pre, decl, sem))
        out.append(",\n".join(plines))
        out.append(")")
        out.append("{")
        if self.temps:
            regs = ", ".join("r%d" % i for i in range(self.temps))
            out.append("  float4 %s;" % regs)
        for reg, (size, comps) in sorted(self.itemps.items()):
            out.append("  float4 x%d[%d];" % (reg, size))
        for l in locals_:
            out.append("  " + l)
        out.append("  uint4 bitmask, uiDest;")
        out.append("  float4 fDest;")
        out.append("")
        for l in prologue:
            out.append("  " + l)
        if prologue:
            out.append("")
        out += body
        if self.epilogue and not (body and body[-1].strip() == "return;"):
            for l in self.epilogue:
                out.append("  " + l)
        out.append("}")
        return "\n".join(out) + "\n"

    # -- per-instruction translation ---------------------------------------
    def _translate(self, ins):
        nm = ins.name
        ops = ins.operands
        sat = ins.saturate
        # control flow
        if nm == "IF":
            self.emit("if (%s != 0) {" % self._cond(ins, ops[0]) if ins.test_nz else "if (%s == 0) {" % self._cond(ins, ops[0]))
            self.indent += 1
            return
        if nm == "ELSE":
            self.indent -= 1
            self.emit("} else {")
            self.indent += 1
            return
        if nm in ("ENDIF", "ENDLOOP", "ENDSWITCH"):
            self.indent -= 1
            self.emit("}")
            return
        if nm == "LOOP":
            self.emit("while (true) {")
            self.indent += 1
            return
        if nm == "BREAK":
            self.emit("break;")
            return
        if nm == "CONTINUE":
            self.emit("continue;")
            return
        if nm == "RETC" and self.epilogue:
            self.emit("if (%s %s 0) {" % (self._cond(ins, ops[0]), "!=" if ins.test_nz else "=="))
            for l in self.epilogue:
                self.emit("  " + l)
            self.emit("  return;")
            self.emit("}")
            return
        if nm in ("BREAKC", "CONTINUEC", "RETC", "DISCARD"):
            what = {"BREAKC": "break", "CONTINUEC": "continue", "RETC": "return", "DISCARD": "discard"}[nm]
            self.emit("if (%s %s 0) %s;" % (self._cond(ins, ops[0]), "!=" if ins.test_nz else "==", what))
            return
        if nm == "RET":
            for l in self.epilogue:
                self.emit(l)
            self.emit("return;")
            return
        if nm == "SWITCH":
            self.emit("switch (%s) {" % self.src(ops[0], INT, 1))
            self.indent += 1
            return
        if nm == "CASE":
            self.indent -= 1
            self.emit("case %s:" % fmt_int(ops[0].imm[0]))
            self.indent += 1
            return
        if nm == "DEFAULT":
            self.indent -= 1
            self.emit("default:")
            self.indent += 1
            return
        if nm in ("NOP", "LABEL"):
            return
        if nm in ("EMIT", "EMIT_STREAM"):
            self.emit("// emit vertex (append outputs to the stream here)")
            return
        if nm in ("CUT", "CUT_STREAM"):
            self.emit("// restart strip")
            return
        if nm == "EMITTHENCUT" or nm == "EMITTHENCUT_STREAM":
            self.emit("// emit vertex then restart strip")
            return
        if nm == "SYNC":
            f = ins.control
            if f & 2 and f & 1:
                fn = "GroupMemoryBarrierWithGroupSync" if not f & 8 else "AllMemoryBarrierWithGroupSync"
            elif f & 8:
                fn = "AllMemoryBarrier" if not f & 1 else "AllMemoryBarrierWithGroupSync"
            elif f & 4:
                fn = "DeviceMemoryBarrier" if not f & 1 else "DeviceMemoryBarrierWithGroupSync"
            else:
                fn = "GroupMemoryBarrier" if not f & 1 else "GroupMemoryBarrierWithGroupSync"
            self.emit("%s();" % fn)
            return

        d = ops[0] if ops else None
        if nm in ("MOV",):
            self.assign(d, self.src(ops[1], FLOAT, 0, mask=self._dmask(d)), FLOAT, sat)
            return
        if nm in FLOAT_BIN:
            m = self._dmask(d)
            self.assign(d, "%s %s %s" % (self.src(ops[1], FLOAT, 0, mask=m), FLOAT_BIN[nm],
                                         self._paren(self.src(ops[2], FLOAT, 0, mask=m))), FLOAT, sat)
            return
        if nm == "MAD":
            m = self._dmask(d)
            a, b, c = (self.src(x, FLOAT, 0, mask=m) for x in ops[1:4])
            self.assign(d, "%s * %s + %s" % (a, self._paren(b), self._paren(c)), FLOAT, sat)
            return
        if nm in FLOAT_FUNC1:
            m = self._dmask(d)
            self.assign(d, "%s(%s)" % (FLOAT_FUNC1[nm], self.src(ops[1], FLOAT, 0, mask=m)), FLOAT, sat)
            return
        if nm in FLOAT_FUNC2:
            m = self._dmask(d)
            self.assign(d, "%s(%s, %s)" % (FLOAT_FUNC2[nm], self.src(ops[1], FLOAT, 0, mask=m),
                                           self.src(ops[2], FLOAT, 0, mask=m)), FLOAT, sat)
            return
        if nm in ("DP2", "DP3", "DP4"):
            k = int(nm[2])
            a = self.src(ops[1], FLOAT, k, comps=list(ops[1].swizzle[:k]) if ops[1].type != 4 else list(range(k)))
            b = self.src(ops[2], FLOAT, k, comps=list(ops[2].swizzle[:k]) if ops[2].type != 4 else list(range(k)))
            self.assign(d, "dot(%s, %s)" % (a, b), FLOAT, sat)
            return
        if nm in FLOAT_CMP:
            m = self._dmask(d)
            n = bin(m).count("1")
            self.assign(d, "%s(%s %s %s)" % (self._cmpcast(n), self.src(ops[1], FLOAT, 0, mask=m),
                                             FLOAT_CMP[nm], self.src(ops[2], FLOAT, 0, mask=m)), INT)
            return
        if nm in INT_CMP:
            sym, tp = INT_CMP[nm]
            m = self._dmask(d)
            n = bin(m).count("1")
            self.assign(d, "%s(%s %s %s)" % (self._cmpcast(n), self.src(ops[1], tp, 0, mask=m),
                                             sym, self.src(ops[2], tp, 0, mask=m)), INT)
            return
        if nm == "MOVC":
            m = self._dmask(d)
            c = self.src(ops[1], UINT, 0, mask=m)
            self.assign(d, "(%s != 0) ? %s : %s" % (c, self.src(ops[2], FLOAT, 0, mask=m),
                                                     self.src(ops[3], FLOAT, 0, mask=m)), FLOAT, sat)
            return
        if nm == "SWAPC":
            m0, m1 = self._dmask(ops[0]), self._dmask(ops[1])
            c = ops[2]
            self.emit("fDest = (%s != 0) ? %s : %s;" % (self.src(c, UINT, 4, comps=[0, 1, 2, 3] if c.type == 4 else list(c.swizzle)),
                                                       self._full(ops[4]), self._full(ops[3])))
            self.emit("uiDest = asuint((%s != 0) ? %s : %s);" % (self.src(c, UINT, 4, comps=[0, 1, 2, 3] if c.type == 4 else list(c.swizzle)),
                                                                self._full(ops[3]), self._full(ops[4])))
            self._assign_from_tmp(ops[0], "fDest", FLOAT)
            self._assign_from_tmp(ops[1], "asfloat(uiDest)", FLOAT)
            return
        if nm in INT_BIN:
            sym, tp = INT_BIN[nm]
            if nm in ("IMUL", "UMUL", "UDIV"):
                # two destinations: (hi, lo) for mul, (quot, rem) for udiv
                dhi, dlo = ops[0], ops[1]
                a, b = ops[2], ops[3]
                if nm == "UDIV":
                    if dhi.type != 13:
                        m = self._dmask(dhi)
                        self.assign(dhi, "%s / %s" % (self.src(a, UINT, 0, mask=m), self.src(b, UINT, 0, mask=m)), UINT)
                    if dlo.type != 13:
                        m = self._dmask(dlo)
                        self.assign(dlo, "%s %% %s" % (self.src(a, UINT, 0, mask=m), self.src(b, UINT, 0, mask=m)), UINT)
                    return
                if dhi.type != 13:
                    self.emit("// high 32 bits of %s multiply not representable; approximated" % nm.lower())
                    m = self._dmask(dhi)
                    self.assign(dhi, "0", tp)
                if dlo.type != 13:
                    m = self._dmask(dlo)
                    self.assign(dlo, "%s * %s" % (self.src(a, tp, 0, mask=m), self._paren(self.src(b, tp, 0, mask=m))), tp)
                return
            m = self._dmask(d)
            a = self.src(ops[1], tp, 0, mask=m)
            b = self.src(ops[2], tp if nm not in ("ISHL", "ISHR", "USHR") else UINT, 0, mask=m)
            if nm in ("ISHL", "ISHR", "USHR"):
                b = "(%s & 31)" % b if ops[2].type != 4 else b
            self.assign(d, "%s %s %s" % (a, sym, self._paren(b)), tp)
            return
        if nm in INT_FUNC2:
            fn, tp = INT_FUNC2[nm]
            m = self._dmask(d)
            self.assign(d, "%s(%s, %s)" % (fn, self.src(ops[1], tp, 0, mask=m), self.src(ops[2], tp, 0, mask=m)), tp)
            return
        if nm == "IMAD" or nm == "UMAD":
            tp = INT if nm == "IMAD" else UINT
            m = self._dmask(d)
            a, b, c = (self.src(x, tp, 0, mask=m) for x in ops[1:4])
            self.assign(d, "%s * %s + %s" % (a, self._paren(b), self._paren(c)), tp)
            return
        if nm == "INEG":
            m = self._dmask(d)
            self.assign(d, "-%s" % self._paren(self.src(ops[1], INT, 0, mask=m)), INT)
            return
        if nm == "NOT":
            m = self._dmask(d)
            self.assign(d, "~%s" % self._paren(self.src(ops[1], UINT, 0, mask=m)), UINT)
            return
        if nm in ("ITOF", "UTOF"):
            m = self._dmask(d)
            n = bin(m).count("1")
            tp = INT if nm == "ITOF" else UINT
            self.assign(d, "(float%s)%s" % (n if n > 1 else "", self._paren(self.src(ops[1], tp, 0, mask=m))), FLOAT, sat)
            return
        if nm in ("FTOI", "FTOU"):
            m = self._dmask(d)
            n = bin(m).count("1")
            tp = INT if nm == "FTOI" else UINT
            tn = "int" if tp == INT else "uint"
            self.assign(d, "(%s%s)%s" % (tn, n if n > 1 else "", self._paren(self.src(ops[1], FLOAT, 0, mask=m))), tp)
            return
        if nm == "SINCOS":
            ds, dc, a = ops[0], ops[1], ops[2]
            if ds.type != 13:
                self.assign(ds, "sin(%s)" % self.src(a, FLOAT, 0, mask=self._dmask(ds)), FLOAT, sat)
            if dc.type != 13:
                self.assign(dc, "cos(%s)" % self.src(a, FLOAT, 0, mask=self._dmask(dc)), FLOAT, sat)
            return
        if nm in ("F32TOF16",):
            m = self._dmask(d)
            self.assign(d, "f32tof16(%s)" % self.src(ops[1], FLOAT, 0, mask=m), UINT)
            return
        if nm == "F16TOF32":
            m = self._dmask(d)
            self.assign(d, "f16tof32(%s)" % self.src(ops[1], UINT, 0, mask=m), FLOAT, sat)
            return
        if nm in ("COUNTBITS", "FIRSTBIT_HI", "FIRSTBIT_LO", "FIRSTBIT_SHI", "BFREV"):
            fn = {"COUNTBITS": "countbits", "FIRSTBIT_HI": "firstbithigh", "FIRSTBIT_LO": "firstbitlow",
                  "FIRSTBIT_SHI": "firstbithigh", "BFREV": "reversebits"}[nm]
            tp = INT if nm == "FIRSTBIT_SHI" else UINT
            m = self._dmask(d)
            self.assign(d, "%s(%s)" % (fn, self.src(ops[1], tp, 0, mask=m)), UINT)
            return
        if nm in ("UBFE", "IBFE"):
            tp = INT if nm == "IBFE" else UINT
            m = self._dmask(d)
            w = self.src(ops[1], UINT, 0, mask=m)
            o = self.src(ops[2], UINT, 0, mask=m)
            v = self.src(ops[3], tp, 0, mask=m)
            # (v << (32-(w+o))) >> (32-w), with w==0 -> 0
            self.assign(d, "((%s & 31) == 0) ? 0 : ((%s << (32 - ((%s & 31) + (%s & 31)))) >> (32 - (%s & 31)))"
                        % (w, v, w, o, w), tp)
            return
        if nm == "BFI":
            m = self._dmask(d)
            w, o, ins_, base = (self.src(x, UINT, 0, mask=m) for x in ops[1:5])
            self.emit("bitmask.%s = (((1u << (%s & 31)) - 1) << (%s & 31)) & 0xffffffff;" % (_mask_str(m), w, o))
            self.assign(d, "((%s << (%s & 31)) & bitmask.%s) | (%s & ~bitmask.%s)" % (ins_, o, _mask_str(m), base, _mask_str(m)), UINT)
            return
        if nm in ("UADDC", "USUBB"):
            m = self._dmask(ops[0])
            a = self.src(ops[2], UINT, 0, mask=m)
            b = self.src(ops[3], UINT, 0, mask=m)
            sym = "+" if nm == "UADDC" else "-"
            if ops[1].type != 13:
                cm = self._dmask(ops[1])
                ca = self.src(ops[2], UINT, 0, mask=cm)
                cb = self.src(ops[3], UINT, 0, mask=cm)
                cond = "(%s + %s) < %s" % (ca, cb, ca) if nm == "UADDC" else "%s < %s" % (ca, cb)
                self.assign(ops[1], "(%s) ? 1 : 0" % cond, UINT)
            self.assign(ops[0], "%s %s %s" % (a, sym, b), UINT)
            return
        if nm in ("SAMPLE", "SAMPLE_L", "SAMPLE_B", "SAMPLE_D", "SAMPLE_C", "SAMPLE_C_LZ",
                  "GATHER4", "GATHER4_C", "GATHER4_PO", "GATHER4_PO_C", "LOD"):
            self._sample(ins)
            return
        if nm in ("LD", "LD_MS"):
            self._ld(ins)
            return
        if nm == "RESINFO":
            self._resinfo(ins)
            return
        if nm == "BUFINFO":
            tex = self._reg_name(ops[1])
            self.emit("%s.GetDimensions(uiDest.x);" % tex)
            self._assign_from_tmp(d, "uiDest.xxxx", UINT)
            return
        if nm == "SAMPLE_INFO":
            tex = self._reg_name(ops[1]) if ops[1].type != 14 else None
            if tex:
                self.emit("%s.GetDimensions(uiDest.x, uiDest.y, uiDest.z);" % tex)
                self.emit("uiDest = uiDest.zzzz;")
            else:
                self.emit("uiDest = GetRenderTargetSampleCount().xxxx;")
            if ins.control & 1:
                self._res_result(ops[1], d, "uiDest", UINT)
            else:
                self.emit("fDest = (float4)uiDest;")
                self._res_result(ops[1], d, "fDest", FLOAT)
            return
        if nm == "SAMPLE_POS":
            tex = self._reg_name(ops[1])
            self._assign_from_tmp(d, "float4(%s.GetSamplePosition(%s), 0, 0)" % (tex, self.src(ops[2], INT, 1)), FLOAT)
            return
        if nm in ("EVAL_CENTROID", "EVAL_SAMPLE_INDEX", "EVAL_SNAPPED"):
            m = self._dmask(d)
            v = self.src(ops[1], FLOAT, 0, mask=m)
            if nm == "EVAL_CENTROID":
                e = "EvaluateAttributeAtCentroid(%s)" % v
            elif nm == "EVAL_SAMPLE_INDEX":
                e = "EvaluateAttributeAtSample(%s, %s)" % (v, self.src(ops[2], UINT, 1))
            else:
                e = "EvaluateAttributeSnapped(%s, %s)" % (v, self.src(ops[2], INT, 2, comps=[ops[2].swizzle[0], ops[2].swizzle[1]]))
            self.assign(d, e, FLOAT, sat)
            return
        if nm in ("LD_RAW", "LD_STRUCTURED", "LD_UAV_TYPED"):
            self._ld_buffer(ins)
            return
        if nm in ("STORE_RAW", "STORE_STRUCTURED", "STORE_UAV_TYPED"):
            self._store_buffer(ins)
            return
        if nm.startswith("ATOMIC_") or nm.startswith("IMM_ATOMIC_"):
            self._atomic(ins)
            return
        if nm in ("DMOV", "DADD", "DMUL", "DMAX", "DMIN", "DTOF", "FTOD", "DDIV", "DFMA", "DRCP"):
            self.emit("// double-precision op not decompiled: %s" % instruction_asm(ins))
            return
        if nm == "MSAD":
            m = self._dmask(d)
            self.assign(d, "msad4(%s, %s, %s)" % tuple(self.src(x, UINT, 0, mask=m) for x in ops[1:4]), UINT)
            return
        self.emit("// %s" % instruction_asm(ins))

    # helpers
    def _dmask(self, d):
        if d is None or d.type == 13:
            return 0xF
        return d.mask if d.ncomp == 4 else 1

    def _paren(self, s):
        if re.fullmatch(r"-?[A-Za-z_][\w.]*", s) or _is_call(s):
            return s
        if any(c in s for c in " +-*/<>&|^?") and not (s.startswith("(") and s.endswith(")") and _balanced_outer(s)):
            if s.startswith("-") and " " not in s:
                return s
            return "(%s)" % s
        return s

    def _cmpcast(self, n):
        return "-(int%s)" % (n if n > 1 else "") if n > 1 else "-(int)"

    def _cond(self, ins, op):
        return self.src(op, UINT, 1)

    def _full(self, op):
        return self.src(op, FLOAT, 4, comps=[0, 1, 2, 3] if op.type == 4 else list(op.swizzle))

    def _assign_from_tmp(self, d, tmp, etype):
        """Assign d = tmp.<swizzled by dest mask> where tmp is a 4-wide temp."""
        if d is None or d.type == 13:
            return
        m = self._dmask(d)
        comps = _mask_str(m)
        if tmp.endswith(")") or "." not in tmp.split("(")[-1]:
            expr = "(%s).%s" % (tmp, comps) if not tmp.isidentifier() else "%s.%s" % (tmp, comps)
        else:
            base, sw = tmp.rsplit(".", 1)
            expr = "%s.%s" % (base, "".join(sw[i] for i in range(4) if m & (1 << i)))
        self.assign(d, expr, etype)

    def _res_dim(self, ins, rop):
        if ins.res_dim:
            return ins.res_dim
        if rop.type == 7:
            r = self.resources.get(rop.indices[0][0])
            return r[1] if r else 3
        if rop.type == 30:
            r = self.uavs.get(rop.indices[0][0])
            return r[1] if r else 3
        return 3

    def _offset_arg(self, ins, dim):
        if ins.aoffimmi and any(ins.aoffimmi):
            k = OFFSET_DIM.get(dim, 2)
            v = ins.aoffimmi[:k]
            return "int%s(%s)" % (k if k > 1 else "", ", ".join(str(x) for x in v)) if k > 1 else str(v[0])
        return None

    def _res_result(self, rop, d, call, etype=FLOAT):
        """Apply resource-operand swizzle + dest mask to a 4-wide call result."""
        m = self._dmask(d)
        comps = rop.comps_for_mask(m)
        self.assign(d, "%s.%s" % (call, "".join(SWZ[c] for c in comps)), etype)

    def _sample(self, ins):
        nm = ins.name
        ops = ins.operands
        d = ops[0]
        if nm == "LOD":
            coord, rop, sop = ops[1], ops[2], ops[3]
            dim = self._res_dim(ins, rop)
            k = COORD_DIM.get(dim, 2)
            if dim in (7, 8, 10):
                k -= 1
            c = self.src(coord, FLOAT, k, comps=list(range(k)) if coord.type == 4 else list(coord.swizzle[:k]))
            tex = self._reg_name(rop)
            smp = self._reg_name(sop)
            self.emit("fDest.x = %s.CalculateLevelOfDetail(%s, %s);" % (tex, smp, c))
            self.emit("fDest.y = %s.CalculateLevelOfDetailUnclamped(%s, %s);" % (tex, smp, c))
            self.emit("fDest.zw = 0;")
            self._res_result(rop, d, "fDest")
            return
        if nm in ("GATHER4_PO", "GATHER4_PO_C"):
            coord, offs, rop, sop = ops[1], ops[2], ops[3], ops[4]
            rest = ops[5:]
        else:
            coord, rop, sop = ops[1], ops[2], ops[3]
            offs = None
            rest = ops[4:]
        dim = self._res_dim(ins, rop)
        k = COORD_DIM.get(dim, 2)
        c = self.src(coord, FLOAT, k, comps=list(range(k)) if coord.type == 4 else list(coord.swizzle[:k]))
        tex = self._reg_name(rop)
        smp = self._reg_name(sop)
        args = [smp, c]
        if nm == "SAMPLE":
            fn = "Sample"
        elif nm == "SAMPLE_L":
            fn = "SampleLevel"
            args.append(self.src(rest[0], FLOAT, 1))
        elif nm == "SAMPLE_B":
            fn = "SampleBias"
            args.append(self.src(rest[0], FLOAT, 1))
        elif nm == "SAMPLE_D":
            fn = "SampleGrad"
            gk = OFFSET_DIM.get(dim, 2)
            for g in rest[:2]:
                args.append(self.src(g, FLOAT, gk, comps=list(range(gk)) if g.type == 4 else list(g.swizzle[:gk])))
        elif nm == "SAMPLE_C":
            fn = "SampleCmp"
            args.append(self.src(rest[0], FLOAT, 1))
        elif nm == "SAMPLE_C_LZ":
            fn = "SampleCmpLevelZero"
            args.append(self.src(rest[0], FLOAT, 1))
        elif nm in ("GATHER4", "GATHER4_PO"):
            comp = sop.swizzle[0] if sop.sel_mode else 0
            fn = ["GatherRed", "GatherGreen", "GatherBlue", "GatherAlpha"][comp]
        else:
            fn = "GatherCmp"
            args.append(self.src(rest[0], FLOAT, 1))
        off = self._offset_arg(ins, dim)
        if offs is not None:
            ok = OFFSET_DIM.get(dim, 2)
            off = self.src(offs, INT, ok, comps=list(range(ok)) if offs.type == 4 else list(offs.swizzle[:ok]))
        if off:
            args.append(off)
        call = "%s.%s(%s)" % (tex, fn, ", ".join(args))
        if fn in ("SampleCmp", "SampleCmpLevelZero"):
            self.assign(d, call, FLOAT, ins.saturate)
            return
        if fn.startswith("Gather"):
            self._res_result(rop if rop.sel_mode == 1 else rop, d, call)
            return
        m = self._dmask(d)
        comps = rop.comps_for_mask(m)
        ret = self._res_ret_type(rop)
        expr = "%s.%s" % (call, "".join(SWZ[c] for c in comps))
        self.assign(d, expr, ret, ins.saturate)

    def _res_ret_type(self, rop):
        r = self.resources.get(rop.indices[0][0]) if rop.type == 7 and rop.indices else None
        if r and r[0] == "tex" and r[2]:
            return {3: INT, 4: UINT}.get(r[2][0], FLOAT)
        return FLOAT

    def _ld(self, ins):
        ops = ins.operands
        d, coord, rop = ops[0], ops[1], ops[2]
        dim = self._res_dim(ins, rop)
        tex = self._reg_name(rop)
        if dim == 1:
            c = self.src(coord, INT, 1, comps=[0] if coord.type == 4 else [coord.swizzle[0]])
            args = [c]
        elif ins.name == "LD_MS" or dim in (4, 9):
            k = COORD_DIM.get(dim, 2)
            c = self.src(coord, INT, k, comps=list(range(k)) if coord.type == 4 else list(coord.swizzle[:k]))
            args = [c, self.src(ops[3], INT, 1)]
        else:
            k = COORD_DIM.get(dim, 2) + 1
            c = self.src(coord, INT, k, comps=list(range(k)) if coord.type == 4 else list(coord.swizzle[:k]))
            args = [c]
        off = self._offset_arg(ins, dim)
        if off and dim != 1:
            args.append(off)
        call = "%s.Load(%s)" % (tex, ", ".join(args))
        m = self._dmask(d)
        comps = rop.comps_for_mask(m)
        self.assign(d, "%s.%s" % (call, "".join(SWZ[c] for c in comps)), self._res_ret_type(rop))

    def _resinfo(self, ins):
        ops = ins.operands
        d, mip, rop = ops[0], ops[1], ops[2]
        dim = self._res_dim(ins, rop)
        tex = self._reg_name(rop)
        mode = ins.control & 3
        m = self.src(mip, UINT, 1)
        if dim in (2,):
            self.emit("%s.GetDimensions(%s, uiDest.x, uiDest.w);" % (tex, m))
            self.emit("uiDest.yz = 0;")
        elif dim in (3, 6):
            self.emit("%s.GetDimensions(%s, uiDest.x, uiDest.y, uiDest.w);" % (tex, m))
            self.emit("uiDest.z = 0;")
        elif dim in (5, 8, 10):
            self.emit("%s.GetDimensions(%s, uiDest.x, uiDest.y, uiDest.z, uiDest.w);" % (tex, m))
        elif dim == 7:
            self.emit("%s.GetDimensions(%s, uiDest.x, uiDest.y, uiDest.w);" % (tex, m))
            self.emit("uiDest.z = 0;")
        else:
            self.emit("%s.GetDimensions(uiDest.x, uiDest.y, uiDest.z);" % tex)
            self.emit("uiDest.w = 1;")
        if mode == 2:
            self._res_result(rop, d, "uiDest", UINT)
        elif mode == 1:
            self.emit("fDest = float4(1.0 / (float3)uiDest.xyz, (float)uiDest.w);")
            self._res_result(rop, d, "fDest", FLOAT)
        else:
            self.emit("fDest = (float4)uiDest;")
            self._res_result(rop, d, "fDest", FLOAT)

    def _ld_buffer(self, ins):
        nm = ins.name
        ops = ins.operands
        d = ops[0]
        if nm == "LD_RAW":
            addr, rop = ops[1], ops[2]
            buf = self._reg_name(rop) if rop.type != 31 else "g%d" % rop.indices[0][0]
            a = self.src(addr, UINT, 1)
            if rop.type == 31:
                self.emit("uiDest.x = g%d[(%s) / 4 + 0];" % (rop.indices[0][0], a))
                self.emit("uiDest.y = g%d[(%s) / 4 + 1];" % (rop.indices[0][0], a))
                self.emit("uiDest.z = g%d[(%s) / 4 + 2];" % (rop.indices[0][0], a))
                self.emit("uiDest.w = g%d[(%s) / 4 + 3];" % (rop.indices[0][0], a))
            else:
                self.emit("uiDest = %s.Load4(%s);" % (buf, a))
            self._res_result(rop, d, "uiDest", UINT)
            return
        if nm == "LD_STRUCTURED":
            idx, off, rop = ops[1], ops[2], ops[3]
            i = self.src(idx, UINT, 1)
            o = self.src(off, UINT, 1)
            if rop.type == 31:
                g = "g%d" % rop.indices[0][0]
                for k, c in enumerate("xyzw"):
                    self.emit("uiDest.%s = %s[%s][(%s) / 4 + %d];" % (c, g, i, o, k))
            else:
                buf = self._reg_name(rop)
                for k, c in enumerate("xyzw"):
                    self.emit("uiDest.%s = %s[%s].data[(%s) / 4 + %d];" % (c, buf, i, o, k))
            self._res_result(rop, d, "uiDest", UINT)
            return
        # typed uav load
        addr, rop = ops[1], ops[2]
        dim = self._res_dim(ins, rop)
        k = COORD_DIM.get(dim, 2)
        c = self.src(addr, UINT, k, comps=list(range(k)) if addr.type == 4 else list(addr.swizzle[:k]))
        self._res_result(rop, d, "%s[%s]" % (self._reg_name(rop), c), FLOAT)

    def _store_buffer(self, ins):
        nm = ins.name
        ops = ins.operands
        dst = ops[0]
        m = dst.mask if dst.ncomp == 4 else 1
        comps = [i for i in range(4) if m & (1 << i)]
        if nm == "STORE_RAW":
            a = self.src(ops[1], UINT, 1)
            val = ops[2]
            if dst.type == 31:
                g = "g%d" % dst.indices[0][0]
                for j, c in enumerate(comps):
                    self.emit("%s[(%s) / 4 + %d] = %s;" % (g, a, j, self.src(val, UINT, 1, comps=[val.swizzle[c]] if val.type != 4 else [c])))
            else:
                n = len(comps)
                v = self.src(val, UINT, n, mask=m)
                fn = "Store" if n == 1 else "Store%d" % n
                self.emit("%s.%s(%s, %s);" % (self._reg_name(dst), fn, a, v))
            return
        if nm == "STORE_STRUCTURED":
            i = self.src(ops[1], UINT, 1)
            o = self.src(ops[2], UINT, 1)
            val = ops[3]
            for j, c in enumerate(comps):
                v = self.src(val, UINT, 1, comps=[val.swizzle[c]] if val.type != 4 else [c])
                if dst.type == 31:
                    self.emit("g%d[%s][(%s) / 4 + %d] = %s;" % (dst.indices[0][0], i, o, j, v))
                else:
                    self.emit("%s[%s].data[(%s) / 4 + %d] = %s;" % (self._reg_name(dst), i, o, j, v))
            return
        dim = self._res_dim(ins, dst)
        k = COORD_DIM.get(dim, 2)
        addr = ops[1]
        c = self.src(addr, UINT, k, comps=list(range(k)) if addr.type == 4 else list(addr.swizzle[:k]))
        u = self.uavs.get(dst.indices[0][0])
        tp = FLOAT
        if u and u[0] == "tex" and u[2]:
            tp = {3: INT, 4: UINT}.get(u[2][0], FLOAT)
        v = self.src(ops[2], tp, 4, comps=[0, 1, 2, 3] if ops[2].type == 4 else list(ops[2].swizzle))
        self.emit("%s[%s] = %s;" % (self._reg_name(dst), c, v))

    def _atomic(self, ins):
        nm = ins.name
        ops = ins.operands
        fnmap = {"AND": "InterlockedAnd", "OR": "InterlockedOr", "XOR": "InterlockedXor",
                 "IADD": "InterlockedAdd", "IMAX": "InterlockedMax", "IMIN": "InterlockedMin",
                 "UMAX": "InterlockedMax", "UMIN": "InterlockedMin", "EXCH": "InterlockedExchange",
                 "CMP_STORE": "InterlockedCompareStore", "CMP_EXCH": "InterlockedCompareExchange"}
        if nm in ("IMM_ATOMIC_ALLOC", "IMM_ATOMIC_CONSUME"):
            fn = "IncrementCounter" if nm.endswith("ALLOC") else "DecrementCounter"
            self.assign(ops[0], "%s.%s()" % (self._reg_name(ops[1]), fn), UINT)
            return
        imm = nm.startswith("IMM_")
        key = nm.split("ATOMIC_", 1)[1]
        fn = fnmap.get(key, "Interlocked" + key)
        tp = INT if key in ("IMAX", "IMIN", "IADD") else UINT
        if imm:
            dout, res, addr, rest = ops[0], ops[1], ops[2], ops[3:]
        else:
            dout, res, addr, rest = None, ops[0], ops[1], ops[2:]
        if res.type == 31:
            target = "g%d[%s]" % (res.indices[0][0], self.src(addr, UINT, 1)) if False else "g%d[(%s) / 4]" % (res.indices[0][0], self.src(addr, UINT, 1))
        elif res.type == 30:
            u = self.uavs.get(res.indices[0][0])
            if u and u[0] == "raw":
                target = None
            else:
                dim = u[1] if u else 1
                k = COORD_DIM.get(dim, 1)
                target = "%s[%s]" % (self._reg_name(res), self.src(addr, UINT, k, comps=list(range(k)) if addr.type == 4 else list(addr.swizzle[:k])))
        else:
            target = self._reg_name(res)
        vals = [self.src(r, tp, 1) for r in rest]
        if target is None:
            call_args = [self.src(addr, UINT, 1)] + vals
            call = "%s.%s(%s%s)" % (self._reg_name(res), fn, ", ".join(call_args), ", uiDest.x" if imm else "")
        else:
            call = "%s(%s%s)" % (fn, ", ".join([target] + vals), ", uiDest.x" if imm else "")
        self.emit(call + ";")
        if imm and dout is not None and dout.type != 13:
            self._assign_from_tmp(dout, "uiDest.xxxx", UINT)


def _balanced_outer(s):
    depth = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return False
    return depth == 0


def _is_call(s):
    m = re.match(r"^[A-Za-z_]\w*\(", s)
    return bool(m) and s.endswith(")") and _balanced_outer(s[m.end() - 1:])


def _elem_type(e):
    return {1: UINT, 2: INT}.get(e["type"], FLOAT)


def _semantic(e, ptype, is_out):
    name = e["name"]
    up = name.upper()
    if up.startswith("SV_"):
        if up in ("SV_TARGET", "SV_CLIPDISTANCE", "SV_CULLDISTANCE") or e["index"]:
            return "%s%d" % (name, e["index"])
        return name
    return "%s%d" % (name, e["index"])


def decompile(dx, names=None, header_comment=None):
    return Decompiler(dx, names).decompile(header_comment)
