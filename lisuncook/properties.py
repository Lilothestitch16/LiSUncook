"""Tagged UProperty serialization (FPropertyTag), UE 4.14 - 4.27."""
from .archive import ParseError

# Native struct serializers (non-tagged struct bodies)
def _vec(r):
    return {"X": r.f32(), "Y": r.f32(), "Z": r.f32()}


def _vec4(r):
    return {"X": r.f32(), "Y": r.f32(), "Z": r.f32(), "W": r.f32()}


def _vec2(r):
    return {"X": r.f32(), "Y": r.f32()}


def _rot(r):
    return {"Pitch": r.f32(), "Yaw": r.f32(), "Roll": r.f32()}


def _quat(r):
    return {"X": r.f32(), "Y": r.f32(), "Z": r.f32(), "W": r.f32()}


def _lin(r):
    return {"R": r.f32(), "G": r.f32(), "B": r.f32(), "A": r.f32()}


def _col(r):
    b, g, rr, a = r.u8(), r.u8(), r.u8(), r.u8()
    return {"R": rr, "G": g, "B": b, "A": a}


def _box(r):
    return {"Min": _vec(r), "Max": _vec(r), "IsValid": r.u8()}


def _box2d(r):
    return {"Min": _vec2(r), "Max": _vec2(r), "bIsValid": r.u8()}


def _intpt(r):
    return {"X": r.i32(), "Y": r.i32()}


def _intvec(r):
    return {"X": r.i32(), "Y": r.i32(), "Z": r.i32()}


def _guid(r):
    return r.guid()


def _softpath(r):
    a = r.fname()
    s = r.fstring()
    return a + (":" + s if s else "")


def _datetime(r):
    return r.i64()


def _sphere(r):
    return {"Center": _vec(r), "W": r.f32()}


def _matrix(r):
    return [[r.f32() for _ in range(4)] for _ in range(4)]


def _transform_raw(r):
    return {"Rotation": _quat(r), "Translation": _vec(r), "Scale3D": _vec(r)}


def _perplat_int(r):
    v = {"Default": r.i32()}
    return v


def _perplat_float(r):
    return {"Default": r.f32()}


def _perplat_bool(r):
    return {"Default": bool(r.u8())}


def _framenumber(r):
    return r.i32()


def _gameplaytagcontainer(r):
    return r.array(r.fname)


def _rich_curve_key(r):
    return {"InterpMode": r.u8(), "TangentMode": r.u8(), "TangentWeightMode": r.u8(),
            "Time": r.f32(), "Value": r.f32(), "ArriveTangent": r.f32(),
            "ArriveTangentWeight": r.f32(), "LeaveTangent": r.f32(), "LeaveTangentWeight": r.f32()}


def _simple_curve_key(r):
    return {"Time": r.f32(), "Value": r.f32()}


def _navagent(r):
    return {"Value": r.i32()}


def _smartname(r):
    return {"DisplayName": r.fname()}


def _expr_input_base(r):
    v = {"OutputIndex": r.i32(), "InputName": r.fname()}
    masks = [r.i32() for _ in range(5)]
    v["Mask"] = masks
    v["ExpressionName"] = r.fname()
    return v


def _make_input(kind):
    def fn(r):
        v = _expr_input_base(r)
        if kind is None:
            return v
        v["UseConstant"] = r.bool32()
        if kind == "scalar":
            v["Constant"] = r.f32()
        elif kind == "vector":
            v["Constant"] = _vec(r)
        elif kind == "vector2":
            v["Constant"] = {"X": r.f32(), "Y": r.f32()}
        elif kind == "color":
            v["Constant"] = _col(r)
        elif kind == "shadingmodel":
            v["Constant"] = r.u8()
        return v
    return fn


def _material_attributes_input(r):
    v = _expr_input_base(r)
    v["PropertyConnectedBitmask"] = r.u32()
    return v


NATIVE_STRUCTS = {
    "Vector": _vec, "Vector4": _vec4, "Vector2D": _vec2, "Rotator": _rot, "Quat": _quat,
    "LinearColor": _lin, "Color": _col, "Box": _box, "Box2D": _box2d, "IntPoint": _intpt,
    "IntVector": _intvec, "Guid": _guid, "SoftObjectPath": _softpath, "SoftClassPath": _softpath,
    "StringAssetReference": _softpath, "StringClassReference": _softpath,
    "DateTime": _datetime, "Timespan": _datetime, "Sphere": _sphere, "Matrix": _matrix,
    "PerPlatformInt": _perplat_int, "PerPlatformFloat": _perplat_float,
    "PerPlatformBool": _perplat_bool, "FrameNumber": _framenumber,
    "GameplayTagContainer": _gameplaytagcontainer, "RichCurveKey": _rich_curve_key,
    "SimpleCurveKey": _simple_curve_key, "NavAgentSelector": _navagent,
    "SmartName": _smartname, "Plane": _vec4, "Vector_NetQuantize": _vec,
    "Vector_NetQuantize10": _vec, "Vector_NetQuantize100": _vec,
    "Vector_NetQuantizeNormal": _vec,
    "ExpressionInput": _make_input(None), "ScalarMaterialInput": _make_input("scalar"),
    "VectorMaterialInput": _make_input("vector"), "Vector2MaterialInput": _make_input("vector2"),
    "ColorMaterialInput": _make_input("color"),
    "ShadingModelMaterialInput": _make_input("shadingmodel"),
    "MaterialAttributesInput": _material_attributes_input,
}


class PropertyTag:
    __slots__ = ("name", "type", "size", "array_index", "struct_name", "struct_guid",
                 "bool_val", "enum_name", "inner_type", "value_type", "guid")


def read_tag(r):
    name = r.fname()
    if name == "None":
        return None
    t = PropertyTag()
    t.name = name
    t.type = r.fname()
    t.size = r.i32()
    t.array_index = r.i32()
    t.struct_name = t.enum_name = t.inner_type = t.value_type = None
    t.bool_val = None
    if t.type == "StructProperty":
        t.struct_name = r.fname()
        t.struct_guid = r.guid()
    elif t.type == "BoolProperty":
        t.bool_val = r.u8()
    elif t.type in ("ByteProperty", "EnumProperty"):
        t.enum_name = r.fname()
    elif t.type in ("ArrayProperty", "SetProperty"):
        t.inner_type = r.fname()
    elif t.type == "MapProperty":
        t.inner_type = r.fname()
        t.value_type = r.fname()
    has_guid = r.u8()
    t.guid = r.guid() if has_guid else None
    return t


def read_properties(r, end=None):
    """Read a tagged property list until 'None'. Returns an ordered dict-like list."""
    props = {}
    while True:
        tag = read_tag(r)
        if tag is None:
            break
        start = r.pos
        try:
            val = read_value(r, tag, tag.type, tag.size, top=True)
        except ParseError as e:
            r.pos = start
            val = {"__unparsed__": tag.type, "error": str(e),
                   "hex": r.bytes(tag.size).hex() if tag.size < 4096 else "<%d bytes>" % tag.size}
        if r.pos != start + tag.size and tag.type != "BoolProperty":
            # Desync: trust the tag size.
            r.pos = start + tag.size
        key = tag.name if tag.array_index == 0 else "%s[%d]" % (tag.name, tag.array_index)
        if tag.array_index and tag.name in props and not isinstance(props.get(tag.name), list):
            pass
        props[key] = val
    return props


def read_value(r, tag, ptype, size, top=False, in_container=False):
    if ptype == "BoolProperty":
        if in_container:
            return bool(r.u8())
        return bool(tag.bool_val)
    if ptype == "IntProperty":
        return r.i32()
    if ptype == "Int8Property":
        return r.i8()
    if ptype == "Int16Property":
        return r.i16()
    if ptype == "Int64Property":
        return r.i64()
    if ptype == "UInt16Property":
        return r.u16()
    if ptype == "UInt32Property":
        return r.u32()
    if ptype == "UInt64Property":
        return r.u64()
    if ptype == "FloatProperty":
        return r.f32()
    if ptype == "DoubleProperty":
        return r.f64()
    if ptype == "StrProperty":
        return r.fstring()
    if ptype == "NameProperty":
        return r.fname()
    if ptype == "TextProperty":
        return read_text(r)
    if ptype in ("ObjectProperty", "ClassProperty", "WeakObjectProperty",
                 "LazyObjectProperty", "InterfaceProperty"):
        if ptype == "LazyObjectProperty":
            return r.guid()
        return r.obj()
    if ptype in ("SoftObjectProperty", "SoftClassProperty", "AssetObjectProperty"):
        return _softpath(r)
    if ptype == "ByteProperty":
        enum = tag.enum_name if (tag is not None and not in_container) else None
        if enum and enum != "None":
            return r.fname() if size == 8 else r.u8()
        if size == 8 and not in_container:
            return r.fname()
        return r.u8()
    if ptype == "EnumProperty":
        return r.fname()
    if ptype == "StructProperty":
        sname = tag.struct_name if tag is not None else None
        return read_struct(r, sname, size)
    if ptype in ("ArrayProperty", "SetProperty"):
        return read_array(r, tag, size, ptype == "SetProperty")
    if ptype == "MapProperty":
        return read_map(r, tag, size)
    if ptype == "DelegateProperty":
        return {"Object": r.obj(), "Function": r.fname()}
    if ptype == "MulticastDelegateProperty" or ptype.startswith("Multicast"):
        return [{"Object": r.obj(), "Function": r.fname()} for _ in range(r.i32())]
    if ptype == "FieldPathProperty":
        path = r.array(r.fname)
        return {"Path": path, "Owner": r.obj()}
    raise ParseError("unknown property type %s" % ptype)


def read_struct(r, sname, size=None):
    fn = NATIVE_STRUCTS.get(sname)
    if fn is not None:
        start = r.pos
        try:
            v = fn(r)
            if not size or r.pos - start == size:
                return v
        except ParseError:
            pass
        r.pos = start
        if size:
            # the native guess failed; try tagged, else give raw bytes
            try:
                v = read_properties(r)
                if r.pos - start == size:
                    return v
            except ParseError:
                pass
            r.pos = start
            return {"__raw__": r.bytes(size).hex()}
        return fn(r)
    v = read_properties(r)
    return v


def read_array(r, tag, size, is_set):
    start = r.pos
    end = start + size
    if is_set:
        r.i32()  # num to remove
    n = r.i32()
    if n < 0 or n > 1 << 22:
        raise ParseError("bad array count %d" % n)
    inner = tag.inner_type
    out = []
    if inner == "StructProperty":
        if is_set:
            # sets of structs have no inner tag in 4.x
            return {"__set_of_structs__": r.bytes(end - r.pos).hex()}
        inner_tag = read_tag(r)
        if inner_tag is None:
            return out
        sname = inner_tag.struct_name
        for _ in range(n):
            out.append(read_struct(r, sname))
        return out
    if inner == "ByteProperty":
        # Either raw bytes or FNames (enum array). Decide by size.
        body = end - r.pos
        if n and body == n * 8:
            return [r.fname() for _ in range(n)]
        return list(r.bytes(n)) if n < 512 else {"__bytes__": r.bytes(n).hex()}
    if inner == "BoolProperty":
        return [bool(r.u8()) for _ in range(n)]
    for _ in range(n):
        out.append(read_value(r, None, inner, 0, in_container=True))
    return out


def read_map(r, tag, size):
    end = r.pos + size
    nrem = r.i32()
    for _ in range(nrem):
        read_value(r, None, tag.inner_type, 0, in_container=True)
    n = r.i32()
    out = []
    for _ in range(n):
        if tag.inner_type == "StructProperty" or tag.value_type == "StructProperty":
            # Struct keys/values: assume tagged layouts (no struct name available)
            k = (read_properties(r) if tag.inner_type == "StructProperty"
                 else read_value(r, None, tag.inner_type, 0, in_container=True))
            v = (read_properties(r) if tag.value_type == "StructProperty"
                 else read_value(r, None, tag.value_type, 0, in_container=True))
        else:
            k = read_value(r, None, tag.inner_type, 0, in_container=True)
            v = read_value(r, None, tag.value_type, 0, in_container=True)
        out.append({"Key": k, "Value": v})
    if r.pos > end:
        raise ParseError("map overrun")
    return out


def read_text(r):
    flags = r.u32()
    htype = r.i8()
    if htype == -1:  # None
        has = r.bool32()
        return {"CultureInvariant": r.fstring()} if has else ""
    if htype == 0:  # Base
        ns = r.fstring()
        key = r.fstring()
        src = r.fstring()
        return {"Namespace": ns, "Key": key, "SourceString": src}
    if htype == 11:  # StringTableEntry
        return {"TableId": r.fname(), "Key": r.fstring()}
    raise ParseError("unsupported FText history %d" % htype)
