"""Cooked UMaterial / UMaterialInstance decompilation for UE 4.2x."""
import re
import struct

from .archive import Reader, ParseError
from .properties import read_properties
from . import ueshader

MCT = {1: "float1", 2: "float2", 4: "float3", 8: "float4", 15: "float", 16: "Texture2D",
       32: "TextureCube", 64: "VolumeTexture", 128: "StaticBool", 256: "MaterialAttributes",
       512: "TextureExternal"}
FOLDED_OPS = {0: "+", 1: "-", 2: "*", 3: "/", 4: "dot"}
ASSOC = {0: "Layer", 1: "Blend", 2: "Global"}


class UExpr:
    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)

    def to_json(self):
        d = {"Type": self.kind}
        for k, v in self.__dict__.items():
            if k == "kind":
                continue
            d[k] = v.to_json() if isinstance(v, UExpr) else v
        return d

    def hlsl(self):
        k = self.kind
        g = self.__dict__
        if k == "Constant":
            v = g["Value"]
            n = {1: 1, 2: 2, 4: 3, 8: 4, 15: 1}.get(g.get("ValueType", 8), 4)
            comps = [v["R"], v["G"], v["B"], v["A"]][:n]
            if n == 1:
                return _f(comps[0])
            return "float%d(%s)" % (n, ", ".join(_f(c) for c in comps))
        if k == "VectorParameter":
            return 'VectorParam("%s")' % g["Name"]
        if k == "ScalarParameter":
            return 'ScalarParam("%s")' % g["Name"]
        if k in ("TextureParameter", "Texture"):
            return 'Texture[%d]%s' % (g["TextureIndex"], ' "%s"' % g["Name"] if g.get("Name") else "")
        if k == "ComponentSwizzle":
            idx = [g["IndexR"], g["IndexG"], g["IndexB"], g["IndexA"]][:g["NumElements"]]
            return "%s.%s" % (_wrap(g["X"].hlsl()), "".join("rgba"[i] for i in idx if 0 <= i < 4))
        if k == "FoldedMath":
            op = FOLDED_OPS.get(g["Op"], "?")
            if op == "dot":
                return "dot(%s, %s)" % (g["A"].hlsl(), g["B"].hlsl())
            return "(%s %s %s)" % (g["A"].hlsl(), op, g["B"].hlsl())
        if k == "AppendVector":
            return "float4(%s, %s)" % (g["A"].hlsl(), g["B"].hlsl())
        if k in ("Max", "Min", "Fmod"):
            return "%s(%s, %s)" % (k.lower(), g["A"].hlsl(), g["B"].hlsl())
        if k == "Clamp":
            return "clamp(%s, %s, %s)" % (g["Input"].hlsl(), g["Min"].hlsl(), g["Max"].hlsl())
        if k == "Sine":
            return "%s(%s)" % ("cos" if g.get("bIsCosine") else "sin", g["X"].hlsl())
        if k == "Trigonometry":
            return "trig%d(%s%s)" % (g["Op"], g["X"].hlsl(), ", " + g["Y"].hlsl() if g.get("Y") else "")
        if "X" in g and isinstance(g["X"], UExpr):
            fn = {"Saturate": "saturate", "Floor": "floor", "Ceil": "ceil", "Frac": "frac",
                  "Abs": "abs", "Round": "round", "Truncate": "trunc", "Sign": "sign",
                  "SquareRoot": "sqrt", "Length": "length", "Logarithm2": "log2",
                  "Logarithm10": "log10", "Exponential": "exp", "Exponential2": "exp2",
                  "Periodic": "frac"}.get(k, k)
            return "%s(%s)" % (fn, g["X"].hlsl())
        if k in ("Time", "RealTime", "DeltaTime"):
            return "View.%s" % {"Time": "GameTime", "RealTime": "RealTime", "DeltaTime": "DeltaTime"}[k]
        if k == "TextureProperty":
            return "TextureProperty(%s, %d)" % (g["TextureExpression"].hlsl(), g["Property"])
        return k


def _f(v):
    s = "%.6g" % v
    if "." not in s and "e" not in s and "inf" not in s and "nan" not in s:
        s += ".0"
    return s


def _wrap(s):
    return s if re.fullmatch(r"[\w\".()\[\] ]+", s) and not s.startswith("(") else "(%s)" % s


class ExprReader:
    """Reads TRefCountPtr<FMaterialUniformExpression> (type FName + body)."""

    def __init__(self, r):
        self.r = r

    def param_info(self):
        r = self.r
        return {"Name": r.fname(), "Association": ASSOC.get(r.u8(), "?"), "Index": r.i32()}

    def lin(self):
        r = self.r
        return {"R": r.f32(), "G": r.f32(), "B": r.f32(), "A": r.f32()}

    def expr(self, depth=0):
        r = self.r
        if depth > 64:
            raise ParseError("expression too deep")
        tname = r.fname()
        if not tname.startswith("FMaterialUniformExpression"):
            raise ParseError("not a uniform expression: %s" % tname)
        k = tname[len("FMaterialUniformExpression"):]
        if k == "Constant":
            return UExpr("Constant", Value=self.lin(), ValueType=r.u8())
        if k == "VectorParameter":
            pi = self.param_info()
            return UExpr("VectorParameter", Name=pi["Name"], Association=pi["Association"],
                         Index=pi["Index"], DefaultValue=self.lin())
        if k == "ScalarParameter":
            pi = self.param_info()
            return UExpr("ScalarParameter", Name=pi["Name"], Association=pi["Association"],
                         Index=pi["Index"], DefaultValue=r.f32())
        if k in ("TextureParameter", "FlipBookTextureParameter"):
            pi = self.param_info()
            return UExpr("TextureParameter", Name=pi["Name"], Association=pi["Association"],
                         Index=pi["Index"], TextureIndex=r.i32(), TextureLayerIndex=r.i32(),
                         SamplerSource=r.i32(), bVirtual=r.i32())
        if k in ("Texture", "ExternalTexture"):
            return UExpr("Texture", Name=None, TextureIndex=r.i32(), TextureLayerIndex=r.i32(),
                         SamplerSource=r.i32(), bVirtual=r.i32())
        if k == "ComponentSwizzle":
            x = self.expr(depth + 1)
            a, b, c, d, n = (r.i8() for _ in range(5))
            return UExpr("ComponentSwizzle", X=x, IndexR=a, IndexG=b, IndexB=c, IndexA=d, NumElements=n)
        if k == "FoldedMath":
            a = self.expr(depth + 1)
            b = self.expr(depth + 1)
            op = r.u8()
            vt = r.u32()
            return UExpr("FoldedMath", A=a, B=b, Op=op, ValueType=vt)
        if k == "AppendVector":
            a = self.expr(depth + 1)
            b = self.expr(depth + 1)
            return UExpr("AppendVector", A=a, B=b, NumComponentsA=r.u32())
        if k in ("Max", "Min", "Fmod"):
            return UExpr(k, A=self.expr(depth + 1), B=self.expr(depth + 1))
        if k == "Clamp":
            return UExpr(k, Input=self.expr(depth + 1), Min=self.expr(depth + 1), Max=self.expr(depth + 1))
        if k == "Sine":
            return UExpr(k, X=self.expr(depth + 1), bIsCosine=bool(r.u32()))
        if k == "Trigonometry":
            x = self.expr(depth + 1)
            return UExpr(k, X=x, Op=r.u8())
        if k in ("Saturate", "Floor", "Ceil", "Frac", "Abs", "Round", "Truncate", "Sign",
                 "SquareRoot", "Logarithm2", "Logarithm10", "Exponential", "Exponential2",
                 "Periodic"):
            return UExpr(k, X=self.expr(depth + 1))
        if k == "Length":
            return UExpr(k, X=self.expr(depth + 1), ValueType=r.u32())
        if k in ("Time", "RealTime", "DeltaTime", "SceneTextureSize"):
            return UExpr(k)
        if k == "TextureProperty":
            return UExpr(k, TextureExpression=self.expr(depth + 1), Property=r.u8())
        raise ParseError("unknown uniform expression type %s" % tname)

    def expr_array(self):
        n = self.r.i32()
        if n < 0 or n > 4096:
            raise ParseError("bad expression count %d" % n)
        return [self.expr() for _ in range(n)]


class UniformExpressionSet:
    def __init__(self, offset, vectors, scalars, textures2d, cubes, volumes, end):
        self.offset = offset
        self.vectors = vectors
        self.scalars = scalars
        self.textures2d = textures2d
        self.cubes = cubes
        self.volumes = volumes
        self.end = end

    def to_json(self):
        return {"VectorExpressions": [e.to_json() for e in self.vectors],
                "ScalarExpressions": [e.to_json() for e in self.scalars],
                "Texture2DExpressions": [e.to_json() for e in self.textures2d],
                "TextureCubeExpressions": [e.to_json() for e in self.cubes],
                "VolumeTextureExpressions": [e.to_json() for e in self.volumes]}


def _try_set(data, off, names):
    r = Reader(data, off, names)
    er = ExprReader(r)
    try:
        v = er.expr_array()
        s = er.expr_array()
        t = er.expr_array()
        c = er.expr_array()
        vol = er.expr_array()
    except (ParseError, IndexError, struct.error):
        return None
    if not (v or s or t or c or vol):
        return None
    return UniformExpressionSet(off, v, s, t, c, vol, r.pos)


def _merge_ranges(ranges):
    out = []
    for a, b in sorted(r for r in ranges if r[1] > r[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [x[0] for x in out], [x[1] for x in out]


def find_expression_sets(data, start, end, names, skip_ranges=()):
    """Locate serialized FUniformExpressionSets: one regex pass over the FName patterns
    (overlapping matches), skipped ranges checked by binary search."""
    import bisect
    import re
    sets = []
    first = [i for i, n in enumerate(names) if n.startswith("FMaterialUniformExpression")]
    if not first:
        return sets
    pat = re.compile(b"(?=(" + b"|".join(re.escape(struct.pack("<iI", i, 0)) for i in first) + b"))", re.S)
    starts, ends = _merge_ranges(skip_ranges)

    def skipped(off):
        j = bisect.bisect_right(starts, off) - 1
        return j >= 0 and off < ends[j]

    pos = start
    for m in pat.finditer(data, start, end):
        k = m.start()
        if k < pos:
            continue
        # the set begins up to 5 counts (20 bytes) before the first FName
        found = None
        for back in (4, 8, 12, 16, 20):
            off = k - back
            if off < start or skipped(off):
                continue
            # leading counts must be the empty arrays (0) except the last one
            if any(struct.unpack_from("<i", data, q)[0] != 0 for q in range(off, k - 4, 4)):
                continue
            s = _try_set(data, off, names)
            if s is not None:
                found = s
                break
        if found:
            sets.append(found)
            pos = found.end
    return sets


class MaterialResource:
    def __init__(self):
        self.description = None
        self.expressions = None
        self.shaders = []


class DecompiledMaterial:
    def __init__(self, pkg, export):
        self.pkg = pkg
        self.export = export
        self.name = export.name
        self.class_name = pkg.class_name(export)
        self.properties = {}
        self.proxy_names = []
        self.resources = []
        self.children = []
        self.error = None
        self._parse()

    @property
    def expressions(self):
        for res in self.resources:
            if res.expressions:
                return res.expressions
        return None

    def _parse(self):
        pkg = self.pkg
        r, end = pkg.export_reader(self.export)
        self.properties = read_properties(r)
        data = pkg.export_data(self.export)[0]
        tail = r.pos
        # UObject guid flag
        try:
            has_guid = r.u32()
            if has_guid == 1:
                r.guid()
            elif has_guid != 0:
                r.pos = tail
        except ParseError:
            return
        start = r.pos
        # Material resources: int32 NumResources + proxy name map + resources
        try:
            nres = r.i32()
            if not 0 < nres < 64:
                return
            nnames = r.i32()
            if not 0 < nnames < 1 << 16:
                return
            names = []
            for _ in range(nnames):
                names.append(r.fstring())
                r.u32()
            self.proxy_names = names
        except ParseError:
            return
        body = r.pos
        shaders = []
        for off, code in ueshader.iter_shader_blobs(data, body, end):
            shaders.append(ueshader.UEShader(off, code))
        skip = []
        for sh in shaders:
            cs = struct.unpack_from("<I", data, sh.offset + 8)[0]
            skip.append((sh.offset, sh.offset + 12 + cs))
        sets = find_expression_sets(data, body, end, names, skip)
        descs = [(m.start() + body, m.group(1).decode("latin-1"))
                 for m in re.finditer(rb"(Compiling [\x20-\x7e]{5,4000}?)\x00", bytes(data[body:end]))]
        # Split into resources by expression set offsets
        bounds = [s.offset for s in sets] or [body]
        if not sets:
            res = MaterialResource()
            res.shaders = shaders
            self.resources.append(res)
        for i, s in enumerate(sets):
            lo = s.offset
            hi = sets[i + 1].offset if i + 1 < len(sets) else end
            res = MaterialResource()
            res.expressions = s
            res.shaders = [sh for sh in shaders if lo <= sh.offset < hi]
            d = [t for o, t in descs if lo <= o < hi]
            res.description = d[0] if d else None
            self.resources.append(res)
        for res in self.resources:
            if res.shaders:
                ueshader.label_shaders(res.shaders, data, names, res.expressions.offset if res.expressions else body)

    # ---------------------------------------------------------------- naming
    def describe_cb_index(self, index):
        es = self.expressions
        if es is None:
            return None
        nv = len(es.vectors)
        if index < nv:
            e = es.vectors[index]
            return "VectorExpressions[%d] = %s" % (index, e.hlsl())
        j = (index - nv) * 4
        parts = []
        for c in range(4):
            if j + c < len(es.scalars):
                parts.append("%s = %s" % ("xyzw"[c], es.scalars[j + c].hlsl()))
        if parts:
            return "ScalarExpressions: " + "; ".join(parts)
        return None

    def cb_component_name(self, index, comp):
        es = self.expressions
        if es is None:
            return None
        nv = len(es.vectors)
        if index < nv:
            e = es.vectors[index]
            return e.hlsl() + "." + "xyzw"[comp]
        j = (index - nv) * 4 + comp
        if 0 <= j < len(es.scalars):
            return es.scalars[j].hlsl()
        return None

    def material_resource_members(self):
        es = self.expressions
        out = []
        if es is None:
            return out
        for i, e in enumerate(es.textures2d):
            nm = e.hlsl()
            out.append("Material.Texture2D_%d (%s)" % (i, nm))
            out.append("Material.Texture2D_%dSampler (%s)" % (i, nm))
        for i, e in enumerate(es.cubes):
            nm = e.hlsl()
            out.append("Material.TextureCube_%d (%s)" % (i, nm))
            out.append("Material.TextureCube_%dSampler (%s)" % (i, nm))
        for i, e in enumerate(es.volumes):
            nm = e.hlsl()
            out.append("Material.VolumeTexture_%d (%s)" % (i, nm))
            out.append("Material.VolumeTexture_%dSampler (%s)" % (i, nm))
        out.append("Material.Wrap_WorldGroupSettings")
        out.append("Material.Clamp_WorldGroupSettings")
        return out

    def describe_resource(self, res):
        m = self.material_resource_members()
        if res < len(m):
            return m[res]
        return "Material.Resource%d" % res

    # ---------------------------------------------------------------- reports
    def parameter_table(self):
        """Merged list of parameters with defaults (from expressions + uniform set)."""
        params = {}
        for exp in self.pkg.exports:
            if exp.outer != self.export.index + 1:
                continue
            cls = self.pkg.class_name(exp)
            if "Parameter" not in cls:
                continue
            try:
                rr, _ = self.pkg.export_reader(exp)
                pr = read_properties(rr)
            except ParseError:
                continue
            name = pr.get("ParameterName")
            if not name:
                continue
            kind = cls.replace("MaterialExpression", "")
            entry = {"Name": name, "Kind": kind, "Group": pr.get("Group", "None"),
                     "Node": exp.name}
            if "DefaultValue" in pr:
                entry["Default"] = pr["DefaultValue"]
            if "Texture" in pr:
                entry["Default"] = pr["Texture"]
            if "SliderMin" in pr or "SliderMax" in pr:
                entry["Range"] = [pr.get("SliderMin", 0), pr.get("SliderMax", 0)]
            params[name] = entry
        es = self.expressions
        if es:
            for coll, kind in ((es.vectors, "Vector"), (es.scalars, "Scalar"), (es.textures2d, "Texture")):
                for e in coll:
                    for leaf in _leaves(e):
                        if leaf.kind in ("VectorParameter", "ScalarParameter", "TextureParameter"):
                            nm = leaf.Name
                            if nm not in params:
                                params[nm] = {"Name": nm, "Kind": leaf.kind, "Group": "(stripped)",
                                              "Node": "(stripped, from shader map)"}
                            if "DefaultValue" in leaf.__dict__ and "Default" not in params[nm]:
                                params[nm]["Default"] = leaf.DefaultValue
        return list(params.values())


def _leaves(e):
    yield e
    for v in e.__dict__.values():
        if isinstance(v, UExpr):
            for x in _leaves(v):
                yield x
