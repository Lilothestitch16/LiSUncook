"""Generate Unreal Editor Python scripts that rebuild materials / instances."""
import re

MATERIAL_PROPERTY = {
    "BaseColor": "MP_BASE_COLOR", "Metallic": "MP_METALLIC", "Specular": "MP_SPECULAR",
    "Roughness": "MP_ROUGHNESS", "Anisotropy": "MP_ANISOTROPY", "EmissiveColor": "MP_EMISSIVE_COLOR",
    "Opacity": "MP_OPACITY", "OpacityMask": "MP_OPACITY_MASK", "Normal": "MP_NORMAL",
    "Tangent": "MP_TANGENT", "WorldPositionOffset": "MP_WORLD_POSITION_OFFSET",
    "WorldDisplacement": "MP_WORLD_DISPLACEMENT",
    "TessellationMultiplier": "MP_TESSELLATION_MULTIPLIER", "SubsurfaceColor": "MP_SUBSURFACE_COLOR",
    "ClearCoat": "MP_CUSTOM_DATA0", "ClearCoatRoughness": "MP_CUSTOM_DATA1",
    "AmbientOcclusion": "MP_AMBIENT_OCCLUSION", "Refraction": "MP_REFRACTION",
    "PixelDepthOffset": "MP_PIXEL_DEPTH_OFFSET",
    "ShadingModelFromMaterialExpression": "MP_SHADING_MODEL",
}
for _i in range(8):
    MATERIAL_PROPERTY["CustomizedUVs[%d]" % _i] = "MP_CUSTOMIZED_U_VS%d" % _i
MATERIAL_PROPERTY["CustomizedUVs"] = "MP_CUSTOMIZED_U_VS0"
MATERIAL_PROPERTY["Tangent"] = "MP_TANGENT"

SKIP_MATERIAL_PROPS = {"StateId", "CachedQualityLevelsUsed", "TextureStreamingData", "Expressions",
                       "ShadingModels", "MaterialFunctionInfos", "MaterialParameterCollectionInfos",
                       "LightingGuid", "ParameterGroupData", "ReferencedTextureGuids",
                       "CachedExpressionData", "bCanMaskedBeAssumedOpaque", "EditorComments",
                       "ExpressionTextureReferences"}
SKIP_EXPR_PROPS = {"Material", "Function", "ExpressionGUID", "Outputs", "FunctionInputs",
                   "FunctionOutputs", "MaterialExpressionEditorX", "MaterialExpressionEditorY",
                   "MaterialExpressionGuid", "bCollapsed", "SubsurfaceProfile"}
PIN_RENAME = {
    "MaterialExpressionTextureSample": {"Coordinates": "UVs", "TextureObject": "Tex", "MipValue": "Apply View MipBias"},
    "MaterialExpressionTextureSampleParameter2D": {"Coordinates": "UVs", "TextureObject": "Tex"},
    "MaterialExpressionTextureSampleParameterCube": {"Coordinates": "UVs", "TextureObject": "Tex"},
    "MaterialExpressionStaticSwitchParameter": {"A": "True", "B": "False"},
    "MaterialExpressionStaticSwitch": {"A": "True", "B": "False"},
}
OUTPUT_NAMES = {
    "MaterialExpressionTextureSample": ["RGB", "R", "G", "B", "A", "RGBA"],
    "MaterialExpressionTextureSampleParameter2D": ["RGB", "R", "G", "B", "A", "RGBA"],
    "MaterialExpressionTextureSampleParameterCube": ["RGB", "R", "G", "B", "A", "RGBA"],
    "MaterialExpressionVectorParameter": ["", "R", "G", "B", "A"],
    "MaterialExpressionTextureCoordinate": [""],
}


def snake(name):
    if name.startswith("b") and len(name) > 1 and name[1].isupper():
        name = name[1:]
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name)
    s = re.sub(r"(?<=[A-Z])([A-Z][a-z])", r"_\1", s)
    return s.lower()


def enum_member(value):
    """'MSM_PreintegratedSkin' -> 'MSM_PREINTEGRATED_SKIN'"""
    if "::" in value:
        value = value.split("::", 1)[1]
    m = re.match(r"^([A-Z0-9]+_)(.*)$", value)
    prefix, rest = (m.group(1), m.group(2)) if m else ("", value)
    rest = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", rest)
    return (prefix + rest).upper()


ENUM_TYPES = {"ShadingModel": "MaterialShadingModel", "BlendMode": "BlendMode",
              "MaterialDomain": "MaterialDomain", "TranslucencyLightingMode": "TranslucencyLightingMode",
              "SamplerSource": "SamplerSourceMode", "SamplerType": "MaterialSamplerType",
              "DecalBlendMode": "DecalBlendMode", "TranslucencyPass": "MaterialTranslucencyPass",
              "BlendableLocation": "BlendableLocation", "RefractionMode": "RefractionMode",
              "MaterialDecalResponse": "MaterialDecalResponse"}


def obj_path(ref):
    """"Class'/Game/Path/Asset.Asset'" -> '/Game/Path/Asset.Asset'"""
    if not isinstance(ref, str):
        return None
    m = re.match(r"^\w+'(.*)'$", ref)
    return m.group(1) if m else None


def py_value(key, v):
    if isinstance(v, bool):
        return repr(v)
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        p = obj_path(v)
        if p:
            if ":" in p:
                return None
            return "unreal.load_asset(%s)" % pystr(p.split(".")[0])
        if key in ENUM_TYPES or re.match(r"^[A-Z]{2,}_\w+$", v):
            et = ENUM_TYPES.get(key)
            if et:
                return "getattr(unreal.%s, %r, None)" % (et, enum_member(v))
            return None
        return pystr(v)
    if isinstance(v, dict):
        if set(v) == {"R", "G", "B", "A"}:
            return "unreal.LinearColor(%r, %r, %r, %r)" % (v["R"], v["G"], v["B"], v["A"])
        if set(v) == {"X", "Y", "Z"}:
            return "unreal.Vector(%r, %r, %r)" % (v["X"], v["Y"], v["Z"])
    return None


def pystr(s):
    """String literal valid and identical in Python 2.7 (UE 4.23) and Python 3."""
    return "u" + ascii(str(s))


HEADER = '''# -*- coding: utf-8 -*-
# Auto-generated by LiS Uncook for Unreal Engine 4.23 (Python 2.7) and later. Run inside the Unreal Editor:
#   Edit > Editor Preferences > enable Python, then  File > Execute Python Script...
# Cooked packages do not contain the full node graph; nodes that were stripped by the
# cooker are recreated as labelled placeholders without their inputs. Use the decompiled
# shaders (Shaders/*.hlsl) and the .material.txt report to fill in the missing math.
import unreal

mel = unreal.MaterialEditingLibrary
asset_tools = unreal.AssetToolsHelpers.get_asset_tools()


def _set(obj, prop, value):
    if value is None:
        return
    try:
        obj.set_editor_property(prop, value)
    except Exception as e:
        unreal.log_warning("LiSUncook: could not set %s.%s: %s" % (obj.get_name(), prop, e))


def _connect(src, out_name, dst, in_name):
    try:
        if not mel.connect_material_expressions(src, out_name, dst, in_name):
            unreal.log_warning("LiSUncook: link failed %s:%s -> %s:%s" % (src.get_name(), out_name, dst.get_name(), in_name))
    except Exception as e:
        unreal.log_warning("LiSUncook: link error %s" % e)


def _get_or_create(name, path, cls, factory):
    full = path + "/" + name
    if unreal.EditorAssetLibrary.does_asset_exist(full):
        return unreal.EditorAssetLibrary.load_asset(full)
    return asset_tools.create_asset(name, path, cls, factory)


# Substitutes for node classes that may be missing in older engine versions
_FALLBACK_CLASS = {"MaterialExpressionSaturate": "MaterialExpressionClamp",
                   "MaterialExpressionDeltaTime": "MaterialExpressionTime"}


def _new(mat, cls_name, x, y):
    cls = getattr(unreal, cls_name, None)
    if cls is None and cls_name in _FALLBACK_CLASS:
        unreal.log_warning("LiSUncook: %s not available, using %s" % (cls_name, _FALLBACK_CLASS[cls_name]))
        cls = getattr(unreal, _FALLBACK_CLASS[cls_name], None)
    if cls is None:
        unreal.log_error("LiSUncook: node class %s does not exist in this engine version" % cls_name)
        return None
    return mel.create_material_expression(mat, cls, x, y)


# Material output pins hidden from Python in UE4 (EMaterialProperty UMETA(Hidden)).
# Their values are derived from visible neighbours, which keep the same relative order in all 4.x versions.
_MANUAL = []


def _hidden_prop_value(name):
    MP = unreal.MaterialProperty
    try:
        if name in ("MP_CUSTOM_DATA0", "MP_CUSTOM_DATA1"):
            return MP.MP_SUBSURFACE_COLOR.value + (1 if name == "MP_CUSTOM_DATA0" else 2)
        if name == "MP_PIXEL_DEPTH_OFFSET":
            return MP.MP_REFRACTION.value + 9
        if name == "MP_WORLD_POSITION_OFFSET":
            return MP.MP_NORMAL.value + 1
    except Exception:
        pass
    return None


def _connect_output(node, out_name, prop_name, label):
    if node is None:
        return
    MP = unreal.MaterialProperty
    prop = getattr(MP, prop_name, None)
    candidates = [prop] if prop is not None else []
    if prop is None:
        v = _hidden_prop_value(prop_name)
        if v is not None:
            for make in (lambda: MP.cast(v), lambda: v):
                try:
                    candidates.append(make())
                except Exception:
                    pass
    for c in candidates:
        try:
            if mel.connect_material_property(node, out_name, c):
                return
        except Exception:
            pass
    _MANUAL.append(label)
    try:
        node.set_editor_property("desc", "CONNECT THIS TO THE MATERIAL PIN: " + label)
    except Exception:
        pass
    unreal.log_warning("LiSUncook: could not connect %s from Python; connect it by hand (node comment says so)" % label)


def _ci(name):
    c = unreal.CustomInput()
    c.set_editor_property("input_name", name)
    return c


def _custom_inputs(node, names):
    if not names:
        _set(node, "inputs", [])
        return
    if not hasattr(unreal, "CustomInput"):
        _MANUAL.append("Custom node inputs %s" % ", ".join(names))
        unreal.log_warning("LiSUncook: add inputs %s to a Custom node by hand" % ", ".join(names))
        return
    _set(node, "inputs", [_ci(n) for n in names])


def _finish():
    if _MANUAL:
        unreal.log_warning("LiSUncook: MANUAL STEPS NEEDED: " + "; ".join(_MANUAL))

'''


def _expr_input_items(props):
    for k, v in props.items():
        if isinstance(v, dict) and "ExpressionName" in v and "OutputIndex" in v:
            yield k, v
        elif isinstance(v, list):
            for i, it in enumerate(v):
                if isinstance(it, dict) and "ExpressionName" in it and "OutputIndex" in it:
                    yield "%s[%d]" % (k, i), it


def material_script(mat, expr_exports):
    """mat: DecompiledMaterial (UMaterial). expr_exports: [(name, class, props)]."""
    pkg_path = mat.pkg.package_name
    path, name = pkg_path.rsplit("/", 1)
    L = [HEADER]
    L.append("path, name = %s, %s" % (pystr(path), pystr(name)))
    L.append("mat = _get_or_create(name, path, unreal.Material, unreal.MaterialFactoryNew())")
    L.append("mel.delete_all_material_expressions(mat)")
    L.append("")
    L.append("# ---- material settings")
    for k, v in mat.properties.items():
        if k in SKIP_MATERIAL_PROPS or k in MATERIAL_PROPERTY or k.split("[")[0] in MATERIAL_PROPERTY:
            continue
        pv = py_value(k, v)
        if pv is not None:
            L.append("_set(mat, %r, %s)" % (snake(k), pv))
    L.append("")
    L.append("# ---- nodes that survived cooking")
    nodes = {}
    var_of = {}
    for i, (ename, cls, props) in enumerate(expr_exports):
        var = "n%d" % i
        var_of[ename] = var
        nodes[ename] = cls
        x = -700 - 380 * (i // 16)
        y = -600 + 160 * (i % 16)
        L.append("%s = _new(mat, %r, %d, %d)  # %s" % (var, cls, x, y, ename))
        for k, v in props.items():
            if k in SKIP_EXPR_PROPS:
                continue
            if isinstance(v, dict) and "ExpressionName" in v:
                continue
            if k == "MaterialFunction":
                p = obj_path(v)
                if p:
                    L.append("_f = unreal.load_asset(%s)" % pystr(p.split(".")[0]))
                    L.append("if hasattr(%s, 'set_material_function'):\n    %s.set_material_function(_f)\nelse:\n    _set(%s, 'material_function', _f)" % (var, var, var))
                continue
            pv = py_value(k, v)
            if pv is not None:
                L.append("_set(%s, %r, %s)" % (var, snake(k), pv))
    # placeholders for stripped nodes
    referenced = []
    for ename, cls, props in expr_exports:
        for _, inp in _expr_input_items(props):
            n = inp["ExpressionName"]
            if n != "None" and n not in nodes and n not in referenced:
                referenced.append(n)
    for k, v in mat.properties.items():
        if isinstance(v, dict) and v.get("ExpressionName") not in (None, "None"):
            n = v["ExpressionName"]
            if n not in nodes and n not in referenced:
                referenced.append(n)
    if referenced:
        L.append("")
        L.append("# ---- placeholders for nodes stripped by the cooker (inputs unknown; see decompiled HLSL)")
    for j, n in enumerate(referenced):
        var = "p%d" % j
        var_of[n] = var
        cls = re.sub(r"_\d+$", "", n)
        nodes[n] = cls
        x = -300 - 300 * (j // 16)
        y = -600 + 160 * (j % 16)
        L.append("%s = _new(mat, %r, %d, %d)" % (var, cls, x, y))
        L.append("_set(%s, 'desc', %s)" % (var, pystr("STRIPPED IN COOK: " + n)))
    L.append("")
    L.append("# ---- links between nodes")
    for ename, cls, props in expr_exports:
        dst = var_of[ename]
        for pin, inp in _expr_input_items(props):
            src_name = inp["ExpressionName"]
            if src_name in ("None", None) or src_name not in var_of:
                continue
            in_name = PIN_RENAME.get(cls, {}).get(pin, pin.split("[")[0])
            outs = OUTPUT_NAMES.get(nodes.get(src_name), None)
            oi = inp.get("OutputIndex", 0)
            if oi == 0:
                out_name = ""
            elif outs and oi < len(outs):
                out_name = outs[oi]
            else:
                L.append("# %s.%s <- %s output #%d (output name unknown, connect manually)" % (ename, pin, src_name, oi))
                continue
            L.append("_connect(%s, %s, %s, %s)" % (var_of[src_name], pystr(out_name), dst, pystr(in_name)))
    L.append("")
    L.append("# ---- material outputs")
    for k, v in mat.properties.items():
        if not isinstance(v, dict) or "ExpressionName" not in v:
            continue
        mp = MATERIAL_PROPERTY.get(k)
        src = v["ExpressionName"]
        if not mp:
            continue
        if src in ("None", None) or src not in var_of:
            continue
        oi = v.get("OutputIndex", 0)
        outs = OUTPUT_NAMES.get(nodes.get(src), None)
        out_name = "" if oi == 0 else (outs[oi] if outs and oi < len(outs) else None)
        if out_name is None:
            L.append("# %s <- %s output #%d (connect manually)" % (k, src, oi))
            continue
        L.append("_connect_output(%s, %s, %r, %s)" % (var_of[src], pystr(out_name), mp, pystr(k)))
    L.append("")
    L.append("mel.recompile_material(mat)")
    L.append("unreal.EditorAssetLibrary.save_loaded_asset(mat)")
    L.append("unreal.log('LiSUncook: rebuilt %s' % mat.get_path_name())")
    L.append("_finish()")
    return "\n".join(L) + "\n"


def instance_script(mat):
    pkg_path = mat.pkg.package_name
    path, name = pkg_path.rsplit("/", 1)
    p = mat.properties
    L = [HEADER]
    L.append("path, name = %s, %s" % (pystr(path), pystr(name)))
    L.append("mi = _get_or_create(name, path, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())")
    parent = obj_path(p.get("Parent"))
    if parent:
        L.append("parent = unreal.load_asset(%s)" % pystr(parent.split(".")[0]))
        L.append("if parent:\n    mel.set_material_instance_parent(mi, parent) if hasattr(mel, 'set_material_instance_parent') else _set(mi, 'parent', parent)")
    L.append("")
    for it in p.get("ScalarParameterValues", []) or []:
        nm = it.get("ParameterInfo", {}).get("Name") or it.get("ParameterName")
        L.append("mel.set_material_instance_scalar_parameter_value(mi, %s, %r)" % (pystr(nm), it.get("ParameterValue")))
    for it in p.get("VectorParameterValues", []) or []:
        nm = it.get("ParameterInfo", {}).get("Name") or it.get("ParameterName")
        v = it.get("ParameterValue") or {}
        L.append("mel.set_material_instance_vector_parameter_value(mi, %s, unreal.LinearColor(%r, %r, %r, %r))" % (
            pystr(nm), v.get("R", 0), v.get("G", 0), v.get("B", 0), v.get("A", 1)))
    for it in p.get("TextureParameterValues", []) or []:
        nm = it.get("ParameterInfo", {}).get("Name") or it.get("ParameterName")
        tp = obj_path(it.get("ParameterValue"))
        if tp:
            L.append("mel.set_material_instance_texture_parameter_value(mi, %s, unreal.load_asset(%s))" % (pystr(nm), pystr(tp.split(".")[0])))
        else:
            L.append("# texture parameter %r has no texture" % nm)
    sp = p.get("StaticParameters") or {}
    switches = sp.get("StaticSwitchParameters", []) if isinstance(sp, dict) else []
    if switches:
        L.append("")
        L.append("# static switches (UE4 Python has no setter; UE5 has set_material_instance_static_switch_parameter_value)")
    for it in switches:
        nm = (it.get("ParameterInfo") or {}).get("Name")
        val = it.get("Value")
        ov = it.get("bOverride", True)
        L.append("if hasattr(mel, 'set_material_instance_static_switch_parameter_value'):\n"
                 "    mel.set_material_instance_static_switch_parameter_value(mi, %s, %r)\n"
                 "else:\n    unreal.log_warning(%s)" % (pystr(nm), val, pystr("LiSUncook: set static switch '%s' = %s (override=%s) by hand (UE4 Python cannot set static switches)" % (nm, val, ov))))
    masks = sp.get("StaticComponentMaskParameters", []) if isinstance(sp, dict) else []
    for it in masks:
        nm = (it.get("ParameterInfo") or {}).get("Name")
        L.append("# static component mask %r: R=%s G=%s B=%s A=%s" % (nm, it.get("R"), it.get("G"), it.get("B"), it.get("A")))
    bpo = p.get("BasePropertyOverrides")
    if isinstance(bpo, dict) and bpo:
        L.append("")
        L.append("ov = mi.get_editor_property('base_property_overrides')")
        for k, v in bpo.items():
            pv = py_value(k, v)
            if pv is not None:
                L.append("_set(ov, %r, %s)" % (snake(k), pv))
        L.append("_set(mi, 'base_property_overrides', ov)")
    for k in ("PhysMaterial", "SubsurfaceProfile", "bOverrideSubsurfaceProfile"):
        if k in p:
            pv = py_value(k, p[k])
            if pv is not None:
                L.append("_set(mi, %r, %s)" % (snake(k), pv))
    L.append("")
    L.append("mel.update_material_instance(mi)")
    L.append("unreal.EditorAssetLibrary.save_loaded_asset(mi)")
    L.append("unreal.log('LiSUncook: rebuilt %s' % mi.get_path_name())")
    L.append("_finish()")
    return "\n".join(L) + "\n"
