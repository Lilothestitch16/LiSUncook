"""UE 4.2x (Life is Strange Remastered build) semantics for lifted shaders."""
import numpy as np

from .ir import F, U, fbits, ffrom
from .lifter import Context
from .evaluate import Env

# FViewUniformShaderParameters float4 indices in this build (verified on the base pass)
VIEW_SVPOS_TO_TRANSLATED_WORLD = (44, 45, 46, 47)
VIEW_PRE_VIEW_TRANSLATION = 66
# debug/override values and their neutral runtime defaults
VIEW_NEUTRAL = {
    129: (1.0, 1.0, 1.0, 1.0),   # .y PreExposure
    130: (0.0, 0.0, 0.0, 1.0),   # DiffuseOverrideParameter
    131: (0.0, 0.0, 0.0, 1.0),   # SpecularOverrideParameter
    132: (0.0, 0.0, 0.0, 1.0),   # NormalOverrideParameter
    133: (0.0, 1.0, 0.0, 0.0),   # RoughnessOverrideParameter
    134: (0.0, 0.0, 0.0, 0.0),   # debug / out-of-bounds mask
    139: (0.0, 0.0, 0.0, 0.0),   # .x UnlitViewmodeMask
}


def uexpr_width(e):
    k = e.kind
    g = e.__dict__
    if k == "Constant":
        return {1: 1, 2: 2, 4: 3, 8: 4, 15: 1}.get(g.get("ValueType", 8), 4)
    if k == "VectorParameter":
        return 4
    if k == "ScalarParameter":
        return 1
    if k == "ComponentSwizzle":
        return g["NumElements"]
    if k == "AppendVector":
        return min(4, uexpr_width(g["A"]) + uexpr_width(g["B"]))
    if k == "FoldedMath":
        if g["Op"] == 4:
            return 1
        return max(uexpr_width(g["A"]), uexpr_width(g["B"]))
    for key in ("X", "Input", "A"):
        if key in g and hasattr(g[key], "kind"):
            return uexpr_width(g[key])
    return 1


def uexpr_params(e, out=None):
    out = set() if out is None else out
    if e.kind in ("VectorParameter", "ScalarParameter", "TextureParameter"):
        out.add(e.Name)
    for v in e.__dict__.values():
        if hasattr(v, "kind"):
            uexpr_params(v, out)
    return out


def uexpr_eval(e, params, S):
    """Evaluate a uniform expression -> float32 (S,4) (unused lanes replicate)."""
    k = e.kind
    g = e.__dict__

    def w4(a):
        a = np.asarray(a, dtype=F)
        if a.ndim == 1:
            a = np.tile(a, (S, 1))
        if a.shape[1] < 4:
            a = np.concatenate([a, np.repeat(a[:, -1:], 4 - a.shape[1], axis=1)], axis=1)
        return a

    if k == "Constant":
        v = g["Value"]
        return w4([v["R"], v["G"], v["B"], v["A"]])
    if k in ("VectorParameter", "ScalarParameter"):
        return w4(params[g["Name"]])
    if k == "ComponentSwizzle":
        x = uexpr_eval(g["X"], params, S)
        idx = [g["IndexR"], g["IndexG"], g["IndexB"], g["IndexA"]][:g["NumElements"]]
        return w4(x[:, [max(i, 0) for i in idx]])
    if k == "FoldedMath":
        a = uexpr_eval(g["A"], params, S)
        b = uexpr_eval(g["B"], params, S)
        wa, wb = uexpr_width(g["A"]), uexpr_width(g["B"])
        if wa == 1:
            a = np.repeat(a[:, :1], 4, axis=1)
        if wb == 1:
            b = np.repeat(b[:, :1], 4, axis=1)
        with np.errstate(all="ignore"):
            op = g["Op"]
            if op == 0:
                return (a + b).astype(F)
            if op == 1:
                return (a - b).astype(F)
            if op == 2:
                return (a * b).astype(F)
            if op == 3:
                return (a / b).astype(F)
            n = max(wa, wb)
            return w4(np.sum(a[:, :n] * b[:, :n], axis=1, keepdims=True))
    if k == "AppendVector":
        a = uexpr_eval(g["A"], params, S)[:, :uexpr_width(g["A"])]
        b = uexpr_eval(g["B"], params, S)[:, :uexpr_width(g["B"])]
        return w4(np.concatenate([a, b], axis=1)[:, :4])
    with np.errstate(all="ignore"):
        if k in ("Max", "Min"):
            a = uexpr_eval(g["A"], params, S)
            b = uexpr_eval(g["B"], params, S)
            return (np.maximum(a, b) if k == "Max" else np.minimum(a, b)).astype(F)
        if k == "Clamp":
            return np.clip(uexpr_eval(g["Input"], params, S), uexpr_eval(g["Min"], params, S),
                           uexpr_eval(g["Max"], params, S)).astype(F)
        fn = {"Saturate": lambda x: np.clip(x, 0, 1), "Floor": np.floor, "Ceil": np.ceil,
              "Frac": lambda x: x - np.floor(x), "Abs": np.abs, "Round": np.round,
              "Truncate": np.trunc, "Sign": np.sign, "SquareRoot": np.sqrt,
              "Logarithm2": np.log2, "Logarithm10": np.log10, "Exponential": np.exp,
              "Exponential2": np.exp2, "Periodic": lambda x: x - np.floor(x)}.get(k)
        if fn is not None and "X" in g:
            return fn(uexpr_eval(g["X"], params, S)).astype(F)
        if k == "Sine":
            x = uexpr_eval(g["X"], params, S)
            return (np.cos(x) if g.get("bIsCosine") else np.sin(x)).astype(F)
    return np.zeros((S, 4), dtype=F)


ENGINE_PARAMS = {"SelectionColor"}


class UEShaderInfo:
    """Binds a UEShader + DecompiledMaterial: which cbuffer/texture slot is what."""

    def __init__(self, shader, material):
        self.sh = shader
        self.mat = material
        self.es = material.expressions
        ubn = shader.ub_names
        self.ub_names = ubn
        self.mat_slot = ubn.index("Material") if "Material" in ubn else -1
        self.view_slot = ubn.index("View") if "View" in ubn else -1
        self.tex_bind = shader.bindings("texture")
        self.smp_bind = shader.bindings("sampler")
        self.inputs = {}
        if shader.dxbc and shader.dxbc.isgn:
            for e in shader.dxbc.isgn.elements:
                self.inputs.setdefault(e["reg"], []).append(e)

    def input_semantic(self, reg):
        els = self.inputs.get(reg, [])
        return [(e["name"].upper(), e["index"], e["mask"]) for e in els]

    def find_input(self, name, index=0):
        for reg, els in self.inputs.items():
            for e in els:
                if e["name"].upper() == name and e["index"] == index:
                    return reg
        return None

    def material_texture(self, tslot):
        """t-register -> ('2d'|'cube'|'volume', expression index) or None."""
        b = self.tex_bind.get(tslot)
        if not b or b[0] != self.mat_slot or self.es is None:
            return None
        res = b[1]
        n2, nc, nv = len(self.es.textures2d), len(self.es.cubes), len(self.es.volumes)
        if res < 2 * n2:
            return ("2d", res // 2) if res % 2 == 0 else None
        res -= 2 * n2
        if res < 2 * nc:
            return ("cube", res // 2) if res % 2 == 0 else None
        res -= 2 * nc
        if res < 2 * nv:
            return ("volume", res // 2) if res % 2 == 0 else None
        return None

    def texture_expr(self, kind, i):
        coll = {"2d": self.es.textures2d, "cube": self.es.cubes, "volume": self.es.volumes}[kind]
        return coll[i]

    def material_slot_expr(self, index, comp):
        """Material cbuffer float4 index/comp -> ('vec', i, comp) | ('scalar', j) | None."""
        es = self.es
        if es is None:
            return None
        nv = len(es.vectors)
        if index < nv:
            return ("vec", index, comp)
        j = (index - nv) * 4 + comp
        if j < len(es.scalars):
            return ("scalar", j)
        return None


PROBE_INDICES = (130, 131, 132, 133)


class UEContext(Context):
    def __init__(self, g, info, probes=False):
        Context.__init__(self, g)
        self.info = info
        self.probes = probes

    def cb(self, slot, index):
        info = self.info
        g = self.g
        if self.probes and slot == info.view_slot and index in PROBE_INDICES:
            return g.node("cb", (), 4, {"slot": slot, "index": index, "ub": "View", "probe": True}).ref()
        if slot == info.view_slot and index in VIEW_NEUTRAL:
            return g.const(VIEW_NEUTRAL[index])
        if slot == info.view_slot and any(k[0] == index for k in VIEW_NEUTRAL_COMP):
            raw = g.node("cb", (), 4, {"slot": slot, "index": index, "ub": "View"}).ref()
            return g.vec([g.const([VIEW_NEUTRAL_COMP[(index, c)]]) if (index, c) in VIEW_NEUTRAL_COMP else raw.scalar(c)
                          for c in range(4)])
        if slot == info.mat_slot and info.es is not None:
            scal = []
            for c in range(4):
                m = info.material_slot_expr(index, c)
                if m is None:
                    scal.append(g.const([0.0]))
                    continue
                if m[0] == "vec":
                    e = info.es.vectors[m[1]]
                    if uexpr_params(e) <= ENGINE_PARAMS:
                        v = uexpr_eval(e, {p: [0, 0, 0, 0] for p in uexpr_params(e)}, 1)
                        scal.append(g.const([float(v[0, c])]))
                    else:
                        scal.append(g.node("mvec", (), 4, {"i": m[1]}).ref().scalar(c))
                else:
                    e = info.es.scalars[m[1]]
                    if uexpr_params(e) <= ENGINE_PARAMS:
                        v = uexpr_eval(e, {p: [0, 0, 0, 0] for p in uexpr_params(e)}, 1)
                        scal.append(g.const([float(v[0, 0])]))
                    else:
                        scal.append(g.node("mscal", (), 1, {"j": m[1]}).ref())
            return g.vec(scal)
        ubname = info.ub_names[slot] if slot < len(info.ub_names) else "cb%d" % slot
        return g.node("cb", (), 4, {"slot": slot, "index": index, "ub": ubname}).ref()

    def sample(self, op, slot, sampler, coord, extra, offset):
        attrs = {"op": op, "slot": slot, "sampler": sampler}
        mt = self.info.material_texture(slot)
        if mt:
            attrs["mtex"] = mt
        if offset:
            attrs["offset"] = tuple(offset)
        return self.g.node("sample", (coord,) + tuple(extra), 4, attrs).ref()


class UEEnv(Env):
    """Env with random material parameter values flowing through the uniform expressions."""

    def __init__(self, info, samples=96, seed=7, param_values=None):
        Env.__init__(self, samples, seed)
        self.info = info
        self.params = {}
        es = info.es
        names = set()
        if es:
            for coll in (es.vectors, es.scalars):
                for e in coll:
                    names |= uexpr_params(e)
        for n in sorted(names):
            if n in ENGINE_PARAMS:
                self.params[n] = np.zeros((samples, 4), dtype=F)
            elif param_values and n in param_values:
                self.params[n] = np.tile(np.asarray(param_values[n], dtype=F), (samples, 1))
            else:
                self.params[n] = self.rng.uniform(0.1, 1.0, (samples, 4)).astype(F)
        for idx, v in VIEW_NEUTRAL.items():
            self.cb_override[(info.view_slot, idx)] = v
        # sign terms are +-1 at runtime (CullingSign, InvNonUniformScaleAndDeterminantSign.w)
        self.cb_override[(info.view_slot, 135)] = (1.0, 1.0, 1.0, 1.0)
        if "Primitive" in info.ub_names:
            self.cb_override[(info.ub_names.index("Primitive"), 4)] = (1.0, 1.0, 1.0, 1.0)
        self.cb_provider = self._mat_cb
        self.tex_key = self._tex_key
        self._vcache = {}

    def cb(self, slot, index):
        if slot == self.info.view_slot and index in (63, 65):
            # WorldCameraOrigin / WorldViewOrigin == -PreViewTranslation
            pre = ffrom(Env.cb(self, slot, VIEW_PRE_VIEW_TRANSLATION)).copy()
            pre[:, :3] *= -1
            return fbits(pre)
        v = Env.cb(self, slot, index)
        if slot == self.info.view_slot:
            for (i, c), val in VIEW_NEUTRAL_COMP.items():
                if i == index:
                    v = v.copy()
                    v[:, c] = fbits(np.float32(val))
        return v

    def _tex_key(self, slot):
        mt = self.info.material_texture(slot)
        return ("mtex",) + mt if mt else ("t", slot)

    def mvec(self, i):
        if ("v", i) not in self._vcache:
            self._vcache[("v", i)] = uexpr_eval(self.info.es.vectors[i], self.params, self.S)
        return self._vcache[("v", i)]

    def mscal(self, j):
        if ("s", j) not in self._vcache:
            self._vcache[("s", j)] = uexpr_eval(self.info.es.scalars[j], self.params, self.S)[:, :1]
        return self._vcache[("s", j)]

    def _mat_cb(self, slot, index):
        info = self.info
        if slot != info.mat_slot or info.es is None:
            return None
        out = np.zeros((self.S, 4), dtype=F)
        for c in range(4):
            m = info.material_slot_expr(index, c)
            if m is None:
                continue
            if m[0] == "vec":
                out[:, c] = self.mvec(m[1])[:, c]
            else:
                out[:, c] = self.mscal(m[1])[:, 0]
        return out

    def svpos(self, reg):
        return self.input(reg)

    def input(self, reg):
        key = ("in", reg)
        if key not in self._cache:
            sem = self.info.input_semantic(reg)
            name = sem[0][0] if sem else ""
            if name == "SV_POSITION":
                v = np.stack([self.rng.uniform(0, 1920, self.S), self.rng.uniform(0, 1080, self.S),
                              self.rng.uniform(0.01, 1, self.S), self.rng.uniform(1, 100, self.S)], 1)
            elif name == "SV_ISFRONTFACE":
                v = None
                b = np.where(self.rng.uniform(0, 1, self.S) < 0.5, 0xFFFFFFFF, 0).astype(np.uint32)
                self._cache[key] = np.stack([b, b, b, b], 1).astype(np.uint32)
                return self._cache[key]
            elif name == "TEXCOORD" and sem[0][1] in (10, 11):
                v = self.rng.normal(0, 1, (self.S, 4))
                v[:, :3] /= np.linalg.norm(v[:, :3], axis=1, keepdims=True)
                v[:, 3] = np.sign(self.rng.uniform(-1, 1, self.S))
            else:
                v = self.rng.uniform(-2, 2, (self.S, 4))
            self._cache[key] = fbits(v.astype(F))
        return self._cache[key]

    # engine quantities -----------------------------------------------------
    def quantities(self):
        """Reference values (float32 arrays) for engine inputs the material graph can use."""
        info = self.info
        q = {}
        S = self.S
        v_t = info.find_input("TEXCOORD", 10)
        v_n = info.find_input("TEXCOORD", 11)
        v_p = info.find_input("SV_POSITION", 0)
        if v_t is not None and v_n is not None:
            T = ffrom(self.input(v_t))[:, :3].astype(np.float64)
            N4 = ffrom(self.input(v_n)).astype(np.float64)
            N = N4[:, :3]
            B = np.cross(N, T) * N4[:, 3:4]
            q["VertexTangentWS"] = T
            q["VertexNormalWS"] = N
            q["VertexBinormalWS"] = B
            q["_TBN"] = (T, B, N)
        v_f = info.find_input("SV_ISFRONTFACE", 0)
        if v_f is not None and info.view_slot >= 0 and "Primitive" in info.ub_names:
            front = self.input(v_f)[:, 0] != 0
            sgn = np.where(front, 1.0, -1.0)
            sgn = sgn * ffrom(self.cb(info.view_slot, 135))[:, 3] * ffrom(self.cb(info.ub_names.index("Primitive"), 4))[:, 3]
            q["TwoSidedSign"] = sgn[:, None]
        if v_p is not None and info.view_slot >= 0:
            p = ffrom(self.input(v_p)).astype(np.float64)
            rows = [ffrom(self.cb(info.view_slot, i)).astype(np.float64) for i in VIEW_SVPOS_TO_TRANSLATED_WORLD]
            h = p[:, 0:1] * rows[0] + p[:, 1:2] * rows[1] + p[:, 2:3] * rows[2] + rows[3]
            twp = h[:, :3] / h[:, 3:4]
            pre = ffrom(self.cb(info.view_slot, VIEW_PRE_VIEW_TRANSLATION)).astype(np.float64)[:, :3]
            q["TranslatedWorldPosition"] = twp
            q["WorldPosition"] = twp - pre
            q["CameraVectorWS"] = -twp / np.linalg.norm(twp, axis=1, keepdims=True)
            q["CameraPositionWS"] = -pre
        return q


# ---------------------------------------------------------------------------
# Engine uniform buffer member names (UE 4.22 layout; anchors verified against
# this game's shaders: 44, 63, 66, 122, 125, 126, 129.y, 130-133, 134.x, 135.w, 139.x)
def _mat(name, base):
    return {base + i: [("%s[%d]" % (name, i), "float4")] for i in range(4)}


VIEW_FIELDS = {}
for _n, _b in (("TranslatedWorldToClip", 0), ("WorldToClip", 4), ("ClipToWorld", 8), ("TranslatedWorldToView", 12),
               ("ViewToTranslatedWorld", 16), ("TranslatedWorldToCameraView", 20), ("CameraViewToTranslatedWorld", 24),
               ("ViewToClip", 28), ("ViewToClipNoAA", 32), ("ClipToView", 36), ("ClipToTranslatedWorld", 40),
               ("SVPositionToTranslatedWorld", 44), ("ScreenToWorld", 48), ("ScreenToTranslatedWorld", 52)):
    VIEW_FIELDS.update(_mat(_n, _b))
VIEW_FIELDS.update({
    56: [("ViewForward", "float3")], 57: [("ViewUp", "float3")], 58: [("ViewRight", "float3")],
    59: [("HMDViewNoRollUp", "float3")], 60: [("HMDViewNoRollRight", "float3")],
    61: [("InvDeviceZToWorldZTransform", "float4")], 62: [("ScreenPositionScaleBias", "float4")],
    63: [("WorldCameraOrigin", "float3")], 64: [("TranslatedWorldCameraOrigin", "float3")],
    65: [("WorldViewOrigin", "float3")], 66: [("PreViewTranslation", "float3")],
    107: [("PrevWorldCameraOrigin", "float3")], 108: [("PrevWorldViewOrigin", "float3")],
    109: [("PrevPreViewTranslation", "float3")], 122: [("TemporalAAJitter", "float4")],
    123: [("GlobalClippingPlane", "float4")], 124: [("FieldOfViewWideAngles", "float2"), ("PrevFieldOfViewWideAngles", "float2")],
    125: [("ViewRectMin", "float4")], 126: [("ViewSizeAndInvSize", "float4")], 127: [("BufferSizeAndInvSize", "float4")],
    128: [("BufferBilinearUVMinMax", "float4")],
    129: [("NumSceneColorMSAASamples", "int"), ("PreExposure", "float"), ("OneOverPreExposure", "float"), (None, "float")],
    130: [("DiffuseOverrideParameter", "float4")], 131: [("SpecularOverrideParameter", "float4")],
    132: [("NormalOverrideParameter", "float4")],
    133: [("RoughnessOverrideParameter", "float2"), ("PrevFrameGameTime", "float"), ("PrevFrameRealTime", "float")],
    134: [("OutOfBoundsMask", "float"), (None, "float"), (None, "float"), (None, "float")],
    135: [("WorldCameraMovementSinceLastFrame", "float3"), ("CullingSign", "float")],
    136: [("NearPlane", "float"), ("AdaptiveTessellationFactor", "float"), ("GameTime", "float"), ("RealTime", "float")],
    137: [("DeltaTime", "float"), ("MaterialTextureMipBias", "float"), ("MaterialTextureDerivativeMultiply", "float"), ("Random", "uint")],
    138: [("FrameNumber", "uint"), ("StateFrameIndexMod8", "uint"), ("StateFrameIndex", "uint"), ("CameraCut", "float")],
    139: [("UnlitViewmodeMask", "float"), (None, "float"), (None, "float"), (None, "float")],
    140: [("DirectionalLightColor", "float4")], 141: [("DirectionalLightDirection", "float3")],
    146: [("TemporalAAParams", "float4")], 147: [("CircleDOFParams", "float4")],
    150: [("bSubsurfacePostprocessEnabled", "float"), ("GeneralPurposeTweak", "float"), ("DemosaicVposOffset", "float"), (None, "float")],
})
PRIMITIVE_FIELDS = {}
PRIMITIVE_FIELDS.update(_mat("LocalToWorld", 0))
PRIMITIVE_FIELDS.update(_mat("WorldToLocal", 6))
PRIMITIVE_FIELDS.update({4: [("InvNonUniformScaleAndDeterminantSign", "float4")],
                         5: [("ObjectWorldPositionAndRadius", "float4")],
                         18: [("ActorWorldPosition", "float3"), ("UseSingleSampleShadowFromStationaryLights", "float")],
                         19: [("ObjectBounds", "float3"), ("DecalReceiverMask", "float")]})
TYPE_W = {"float": 1, "int": 1, "uint": 1, "float2": 2, "float3": 3, "float4": 4}

# per-component neutral values (index, comp) -> value
VIEW_NEUTRAL_COMP = {(150, 0): 0.0}   # bSubsurfacePostprocessEnabled: keep material base colour untouched


def cb_member_code(ub, index):
    """HLSL expression (float4) that reads cbuffer float4 slot `index` of ub by member name, or None."""
    table = VIEW_FIELDS if ub == "View" else PRIMITIVE_FIELDS if ub == "Primitive" else None
    if table is None or index not in table:
        return None
    parts = []
    for name, typ in table[index]:
        w = TYPE_W[typ]
        if name is None:
            parts.append("0")
        elif typ in ("int", "uint"):
            parts.append("asfloat(%s.%s)" % (ub, name))
        else:
            parts.append("%s.%s" % (ub, name))
    total = sum(TYPE_W[t] for _, t in table[index])
    if total < 4:
        parts.append(",".join(["0"] * (4 - total)))
    return "float4(%s)" % ", ".join(parts)
