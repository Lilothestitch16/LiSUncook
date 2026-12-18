"""Write a restored node graph as an Unreal Editor Python script and an HTML preview."""
import html
import json
import re

from ..rebuild import HEADER, snake, enum_member, obj_path, py_value, SKIP_MATERIAL_PROPS, MATERIAL_PROPERTY, pystr

TEX_HELPER = '''DEFAULT_TEX = {"NORMAL": "/Engine/EngineMaterials/DefaultNormal",
               "COLOR": "/Engine/EngineResources/DefaultTexture"}
WHITE_TEX = "/Engine/EngineResources/WhiteSquareTexture"


def _sampler_from_texture(tex, wanted):
    # the sampler type UE requires for this texture's compression settings
    TC = unreal.TextureCompressionSettings
    cs = tex.get_editor_property("compression_settings")
    srgb = tex.get_editor_property("srgb")
    if cs == getattr(TC, "TC_NORMALMAP", None):
        return "NORMAL"
    if cs == getattr(TC, "TC_GRAYSCALE", None):
        return "GRAYSCALE" if srgb else "LINEAR_GRAYSCALE"
    if cs == getattr(TC, "TC_ALPHA", None):
        return "ALPHA"
    if cs == getattr(TC, "TC_MASKS", None):
        return "MASKS"
    if cs == getattr(TC, "TC_DISTANCE_FIELD_FONT", None):
        return "DISTANCE_FIELD_FONT"
    return "COLOR" if srgb else "LINEAR_COLOR"


def _tex_param(node, path, sampler):
    # Assign a texture and the sampler type that texture needs (UE refuses mismatches)
    if node is None:
        return
    tex = unreal.load_asset(path) if path else None
    if tex is None:
        if path:
            unreal.log_warning("LiSUncook: texture %s not in the project, using an engine default" % path)
        tex = unreal.load_asset(DEFAULT_TEX.get(sampler, WHITE_TEX))
    try:
        actual = _sampler_from_texture(tex, sampler)
        if sampler == "NORMAL" and actual != "NORMAL":
            unreal.log_warning("LiSUncook: %s is not a normal map; using DefaultNormal" % tex.get_name())
            tex = unreal.load_asset(DEFAULT_TEX["NORMAL"])
        elif sampler != "NORMAL" and actual == "NORMAL":
            unreal.log_warning("LiSUncook: %s is a normal map but is read raw; using an engine default" % tex.get_name())
            tex = unreal.load_asset(WHITE_TEX)
            sampler = _sampler_from_texture(tex, sampler)
        else:
            sampler = actual
    except Exception:
        pass
    _set(node, "texture", tex)
    _set(node, "sampler_type", getattr(unreal.MaterialSamplerType, "SAMPLERTYPE_" + sampler, None))

'''

PIN_NAMES = {
    "MaterialExpressionPower": {"Base": "Base", "Exponent": "Exp"},
    "MaterialExpressionLinearInterpolate": {"A": "A", "B": "B", "Alpha": "Alpha"},
    "MaterialExpressionIf": {"A": "A", "B": "B", "AGreaterThanB": "A > B", "AEqualsB": "A == B", "ALessThanB": "A < B"},
    "MaterialExpressionClamp": {"Input": "", "Min": "Min", "Max": "Max"},
    "MaterialExpressionTextureSampleParameter2D": {"Coordinates": "UVs", "MipValue": None, "CoordinatesDX": "DDX(UVs)", "CoordinatesDY": "DDY(UVs)"},
    "MaterialExpressionTextureSampleParameterCube": {"Coordinates": "UVs", "MipValue": None},
    "MaterialExpressionTextureSample": {"Coordinates": "UVs", "MipValue": None, "CoordinatesDX": "DDX(UVs)", "CoordinatesDY": "DDY(UVs)"},
}
ENUMS = {"SamplerType": "MaterialSamplerType", "SamplerSource": "SamplerSourceMode", "MipValueMode": "TextureMipValueMode",
         "OutputType": "CustomMaterialOutputType", "TransformSourceType": "MaterialVectorCoordTransformSource",
         "TransformType": "MaterialVectorCoordTransform"}
OUTPUT_PIN_PROPERTY = {
    "BaseColor": "MP_BASE_COLOR", "Metallic": "MP_METALLIC", "Specular": "MP_SPECULAR", "Roughness": "MP_ROUGHNESS",
    "EmissiveColor": "MP_EMISSIVE_COLOR", "Opacity": "MP_OPACITY", "OpacityMask": "MP_OPACITY_MASK",
    "Normal": "MP_NORMAL", "SubsurfaceColor": "MP_SUBSURFACE_COLOR", "CustomData0": "MP_CUSTOM_DATA0",
    "CustomData1": "MP_CUSTOM_DATA1", "PixelDepthOffset": "MP_PIXEL_DEPTH_OFFSET", "AmbientOcclusion": "MP_AMBIENT_OCCLUSION",
    "Refraction": "MP_REFRACTION", "WorldPositionOffset": "MP_WORLD_POSITION_OFFSET",
}
HEIGHT = {"TextureSampleParameter2D": 290, "TextureSampleParameterCube": 290, "If": 230, "Custom": 160,
          "VectorParameter": 200, "LinearInterpolate": 130, "Transform": 120}
SM_ENUM = {"DefaultLit": "MSM_DefaultLit", "Subsurface": "MSM_Subsurface", "PreintegratedSkin": "MSM_PreintegratedSkin",
           "ClearCoat": "MSM_ClearCoat", "SubsurfaceProfile": "MSM_SubsurfaceProfile", "TwoSidedFoliage": "MSM_TwoSidedFoliage",
           "Hair": "MSM_Hair", "Cloth": "MSM_Cloth", "Eye": "MSM_Eye", "Unlit": "MSM_Unlit"}


def layout(res):
    """Column = longest distance to a material output; returns {node idx: (x, y)}."""
    nodes = res.builder.nodes
    depth = {}
    roots = [o.node for o in res.outputs.values()]
    order = []
    for r in roots:
        stack = [(r, 1)]
        while stack:
            n, d = stack.pop()
            if depth.get(n.idx, 0) >= d:
                continue
            depth[n.idx] = d
            for o in n.inputs.values():
                stack.append((o.node, d + 1))
    cols = {}
    for n in nodes:
        if n.idx in depth:
            cols.setdefault(depth[n.idx], []).append(n)
    pos = {}
    for d, ns in sorted(cols.items()):
        # order nodes in a column by the average y of their consumers to reduce crossings
        def key(n):
            ys = [pos[c.idx][1] for c in nodes if c.idx in pos and any(o.node is n for o in c.inputs.values())]
            return sum(ys) / len(ys) if ys else 0
        ns.sort(key=key)
        y = -60 * len(ns)
        for n in ns:
            h = HEIGHT.get(n.cls[18:], 110)
            pos[n.idx] = (-360 * d, y)
            y += h + 30
    return pos


def _pyval(key, v):
    if key in ENUMS and isinstance(v, str):
        return "getattr(unreal.%s, %r, None)" % (ENUMS[key], enum_member(v))
    if key == "Texture":
        p = obj_path(v)
        return "unreal.load_asset(%s)" % pystr(p.split(".")[0]) if p else None
    if key == "DefaultValue" and isinstance(v, dict):
        return "unreal.LinearColor(%r, %r, %r, %r)" % (v.get("R", 0), v.get("G", 0), v.get("B", 0), v.get("A", 1))
    if key == "Constant" and isinstance(v, dict):
        return "unreal.LinearColor(%r, %r, %r, %r)" % (v["R"], v["G"], v["B"], v["A"])
    if key == "Inputs":
        return None  # handled by _custom_inputs()
    if isinstance(v, (bool, int, float)):
        return repr(v)
    if isinstance(v, str):
        return pystr(v)
    return None


PROP_NAME = {"R": "r", "G": "g", "B": "b", "A": "a", "bIgnorePause": "ignore_pause", "CoordinateIndex": "coordinate_index"}


def graph_script(res, mat, asset_path, settings, title, extra_comment=""):
    path, name = asset_path.rsplit("/", 1)
    pos = layout(res)
    L = [HEADER]
    L.append(TEX_HELPER)
    L.append("# %s" % title)
    L.append("path, name = %s, %s" % (pystr(path), pystr(name)))
    L.append("mat = _get_or_create(name, path, unreal.Material, unreal.MaterialFactoryNew())")
    L.append("mel.delete_all_material_expressions(mat)")
    L.append("")
    L.append("# ---- material settings")
    for k, v in settings:
        L.append("_set(mat, %r, %s)" % (k, v))
    L.append("")
    L.append("# ---- nodes (%d)" % len(pos))
    var = {}
    for n in res.builder.nodes:
        if n.idx not in pos:
            continue
        v = "n%d" % n.idx
        var[n.idx] = v
        x, y = pos[n.idx]
        L.append("%s = _new(mat, %r, %d, %d)" % (v, n.cls, x, y))
        if n.cls == "MaterialExpressionSaturate":
            L.append("if %s is not None and %s.get_class().get_name() != 'MaterialExpressionSaturate':\n"
                     "    _set(%s, 'min_default', 0.0)\n    _set(%s, 'max_default', 1.0)" % (v, v, v, v))
        if n.cls == "MaterialExpressionCustom":
            L.append("_custom_inputs(%s, %r)" % (v, list(n.props.get("Inputs", []))))
        if n.cls.startswith("MaterialExpressionTextureSample"):
            tp = obj_path(n.props.get("Texture")) if n.props.get("Texture") else None
            st = enum_member(n.props.get("SamplerType", "SAMPLERTYPE_Color")).replace("SAMPLERTYPE_", "")
            L.append("_tex_param(%s, %s, %r)%s" % (v, pystr(tp.split(".")[0]) if tp else None, st,
                                                    "  # default texture matched from the material's own texture list" if n.meta.get("texture_guessed") else ""))
        for k, val in n.props.items():
            if k in ("Texture", "SamplerType") and n.cls.startswith("MaterialExpressionTextureSample"):
                continue
            pv = _pyval(k, val)
            if pv is None:
                continue
            L.append("_set(%s, %r, %s)" % (v, PROP_NAME.get(k, snake(k)), pv))
        if n.cls.endswith("Custom") and n.props.get("Inputs"):
            pass
    L.append("")
    L.append("# ---- links")
    for n in res.builder.nodes:
        if n.idx not in pos:
            continue
        pins = PIN_NAMES.get(n.cls, {})
        for pin, o in n.inputs.items():
            if o.node.idx not in var:
                continue
            if n.cls.endswith("Custom"):
                to = pin
            elif pin in pins:
                to = pins[pin]
                if to is None:  # mip pin name depends on mode
                    mode = n.props.get("MipValueMode", "")
                    to = {"TMVM_MipLevel": "MipLevel", "TMVM_MipBias": "MipBias"}.get(mode, "MipLevel")
            elif pin in ("Input",):
                to = ""
            else:
                to = pin
            out = o.name if o.name not in ("RGBA", "_FULL") else ""
            if o.node.cls.endswith("VectorParameter") and o.name == "":
                out = ""
            L.append("_connect(%s, %s, %s, %s)" % (var[o.node.idx], pystr(out), var[n.idx], pystr(to)))
    L.append("")
    L.append("# ---- material outputs")
    for attr, o in res.outputs.items():
        out = o.name if o.name not in ("RGBA", "_FULL") else ""
        if attr == "ClearCoatBottomNormal":
            L.append("cc = _new(mat, 'MaterialExpressionClearCoatNormalCustomOutput', 0, 600)")
            L.append("_connect(%s, %s, cc, u'')" % (var[o.node.idx], pystr(out)))
            continue
        mp = OUTPUT_PIN_PROPERTY.get(attr)
        if not mp:
            L.append("# %s: no material pin in this engine version" % attr)
            continue
        L.append("_connect_output(%s, %s, %r, %s)" % (var[o.node.idx], pystr(out), mp, pystr(pin_label(attr, res))))
    for i, (attr, c) in enumerate(res.constants.items()):
        mp = OUTPUT_PIN_PROPERTY.get(attr)
        cls = {1: "MaterialExpressionConstant", 3: "MaterialExpressionConstant3Vector"}.get(len(c))
        if not mp or not cls:
            continue
        L.append("k%d = _new(mat, %r, -360, %d)" % (i, cls, 700 + 120 * i))
        if len(c) == 1:
            L.append("_set(k%d, 'r', %r)" % (i, c[0]))
        else:
            L.append("_set(k%d, 'constant', unreal.LinearColor(%r, %r, %r, 0.0))" % ((i,) + tuple(c)))
        L.append("_connect_output(k%d, u'', %r, %s)" % (i, mp, pystr(pin_label(attr, res))))
    note = notes_text(res, extra_comment)
    L.append("")
    L.append("cm = _new(mat, 'MaterialExpressionComment', 200, -500)")
    L.append("_set(cm, 'text', %s)" % pystr(note))
    L.append("_set(cm, 'size_x', 520)")
    L.append("_set(cm, 'size_y', 260)")
    L.append("")
    L.append("mel.recompile_material(mat)")
    L.append("unreal.EditorAssetLibrary.save_loaded_asset(mat)")
    L.append("unreal.log('LiSUncook: restored graph for %s' % mat.get_path_name())")
    L.append("_finish()")
    return "\n".join(L) + "\n"


PIN_LABELS = {
    "CustomData0": {"Hair": "Scatter (Custom Data 0)", "Eye": "Iris Mask (Custom Data 0)", "Cloth": "Cloth (Custom Data 0)",
                    "ClearCoat": "Clear Coat"},
    "CustomData1": {"Hair": "Backlit (Custom Data 1)", "Eye": "Iris Distance (Custom Data 1)",
                    "ClearCoat": "Clear Coat Roughness"},
}


def pin_label(attr, res):
    sm = str(res.shading_model).split(" ")[0]
    if attr in PIN_LABELS:
        return PIN_LABELS[attr].get(sm, attr)
    return {"PixelDepthOffset": "Pixel Depth Offset", "EmissiveColor": "Emissive Color", "BaseColor": "Base Color",
            "OpacityMask": "Opacity Mask", "SubsurfaceColor": "Subsurface Color",
            "AmbientOcclusion": "Ambient Occlusion"}.get(attr, attr)


def notes_text(res, extra=""):
    lines = ["Restored by LiS Uncook from %s (%s)" % (res.source_shader.type_name, res.source_shader.vertex_factory),
             "Shading model: %s" % res.shading_model]
    ok = [k for k, v in res.verify.items() if v[0]]
    lines.append("Verified against the compiled shader: " + ", ".join(ok))
    bad = [k for k, v in res.verify.items() if not v[0]]
    if bad:
        lines.append("NOT verified: " + ", ".join(bad))
    if res.switches:
        lines.append("Static switches baked into this permutation: " +
                     ", ".join("%s=%s" % (k, v) for k, v in sorted(res.switches)))
    if res.unresolved:
        lines.append("Unresolved engine inputs (placeholders): " + ", ".join(res.unresolved))
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def settings_for(mat_props, res, is_instance, shaders):
    """List of (python property name, python value) for the restored material."""
    out = []
    if not is_instance:
        for k, v in mat_props.items():
            if k in SKIP_MATERIAL_PROPS or k in MATERIAL_PROPERTY or k.split("[")[0] in MATERIAL_PROPERTY:
                continue
            pv = py_value(k, v)
            if pv is not None:
                out.append((snake(k), pv))
        return out
    sm = SM_ENUM.get(str(res.shading_model).split(" ")[0])
    if sm:
        out.append(("shading_model", "getattr(unreal.MaterialShadingModel, %r, None)" % enum_member(sm)))
    if "OpacityMask" in res.outputs:
        out.append(("blend_mode", "unreal.BlendMode.BLEND_MASKED"))
        if res.opacity_clip is not None:
            out.append(("opacity_mask_clip_value", repr(round(res.opacity_clip, 6))))
    if getattr(res, "forward", False):
        out.append(("blend_mode", "unreal.BlendMode.BLEND_TRANSLUCENT"))
        out.append(("translucency_lighting_mode", "getattr(unreal.TranslucencyLightingMode, 'TLM_SURFACE', None)"))
    if any(n.cls.endswith("TwoSidedSign") for n in res.builder.nodes) or getattr(res, "two_sided", False):
        out.append(("two_sided", "True"))
    vfs = {s.vertex_factory for s in shaders}
    if any(v and "GPUSkin" in v for v in vfs):
        out.append(("used_with_skeletal_mesh", "True"))
    if any(v and "Morph" in v for v in vfs):
        out.append(("used_with_morph_targets", "True"))
    if any(v and "APEXCloth" in v for v in vfs):
        out.append(("used_with_clothing", "True"))
    if any(v and "Instanced" in v for v in vfs):
        out.append(("used_with_instanced_static_meshes", "True"))
    if any(v and "Spline" in v for v in vfs):
        out.append(("used_with_spline_meshes", "True"))
    bpo = mat_props.get("BasePropertyOverrides")
    if isinstance(bpo, dict):
        for k, v in bpo.items():
            if k.startswith("bOverride_") or not bpo.get("bOverride_" + k, False):
                continue
            pv = py_value(k, v)
            if pv is not None:
                out.append((snake(k), pv))
    return out


# ---------------------------------------------------------------------------
def graph_html(res, title):
    """Self-contained HTML/SVG preview of the restored node graph."""
    pos = layout(res)
    nodes = []
    for n in res.builder.nodes:
        if n.idx not in pos:
            continue
        x, y = pos[n.idx]
        short = n.cls[18:]
        label = short
        detail = []
        p = n.props
        if short == "TextureSample":
            label = "Texture Sample"
            if p.get("Texture"):
                detail.append((obj_path(p["Texture"]) or "").rsplit("/", 1)[-1].split(".")[0])
            detail.append(p.get("SamplerType", "").replace("SAMPLERTYPE_", ""))
        elif "ParameterName" in p:
            label = "%s" % p["ParameterName"]
            detail.append(short.replace("TextureSampleParameter", "Texture "))
            if "DefaultValue" in p:
                dv = p["DefaultValue"]
                detail.append(("(%s)" % ", ".join("%.3g" % dv[k] for k in "RGBA")) if isinstance(dv, dict) else "= %.4g" % dv)
            if p.get("Texture"):
                detail.append((obj_path(p["Texture"]) or "").rsplit("/", 1)[-1].split(".")[0])
            if p.get("SamplerType"):
                detail.append(p["SamplerType"].replace("SAMPLERTYPE_", ""))
        elif short.startswith("Constant"):
            if "R" in p and short == "Constant":
                detail.append("%.4g" % p["R"])
            elif "Constant" in p:
                c = p["Constant"]
                detail.append("(%s)" % ", ".join("%.3g" % c[k] for k in ("RGB" if short == "Constant3Vector" else "RGBA")))
            else:
                detail.append("(%.3g, %.3g)" % (p["R"], p["G"]))
        elif short == "ComponentMask":
            detail.append("".join(k for k in "RGBA" if p.get(k)))
        elif short == "Custom":
            detail.append(p.get("Code", "")[:60])
        elif short == "Transform":
            detail.append("Tangent → World")
        elif short == "TextureCoordinate":
            detail.append("UV%d" % p.get("CoordinateIndex", 0))
        pins = list(n.inputs.keys())
        nodes.append({"id": n.idx, "x": x, "y": y, "label": label, "detail": detail, "cls": short, "pins": pins,
                      "inputs": {k: o.node.idx for k, o in n.inputs.items() if o.node.idx in pos},
                      "outs": {k: (o.name if o.name not in ("RGBA", "_FULL") else "") for k, o in n.inputs.items()}})
    outputs = [{"name": k, "src": o.node.idx, "out": o.name if o.name not in ("RGBA", "_FULL") else ""}
               for k, o in res.outputs.items() if o.node.idx in pos]
    data = json.dumps({"nodes": nodes, "outputs": outputs, "notes": notes_text(res),
                       "constants": res.constants})
    return HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{margin:0;background:#1e1e1e;color:#ddd;font:12px/1.35 Segoe UI,Roboto,Arial,sans-serif;overflow:hidden}
#hud{position:fixed;left:10px;top:10px;z-index:2;background:#000a;padding:8px 12px;border-radius:6px;max-width:620px;white-space:pre-wrap}
#hud b{color:#fff;font-size:14px}
svg{width:100vw;height:100vh;cursor:grab;background:
 linear-gradient(#262626 1px,transparent 1px) 0 0/16px 16px,linear-gradient(90deg,#262626 1px,#1e1e1e 1px) 0 0/16px 16px}
.node rect.body{fill:#2b2b2b;stroke:#111;stroke-width:1.5;rx:6}
.node rect.head{rx:6}
.node text{fill:#eee;font-size:12px}
.node text.d{fill:#aaa;font-size:11px}
.pin{fill:#8fd18f}.wire{fill:none;stroke:#bbb;stroke-width:1.6;opacity:.8}
.wire:hover{stroke:#ffd54a;stroke-width:3}
.out rect{fill:#3a2a1a;stroke:#a0703a}
</style></head><body>
<div id="hud"><b>__TITLE__</b>
<span id="notes"></span>
Drag to pan, scroll to zoom.</div>
<svg id="s"><g id="vp"></g></svg>
<script>
const D=__DATA__;
document.getElementById('notes').textContent='\n'+D.notes+'\n';
const NS='http://www.w3.org/2000/svg',vp=document.getElementById('vp');
const W=250,HEAD=22,ROW=18;
const colors={TextureSample:'#3d5a8a',TextureSampleParameter2D:'#3d5a8a',TextureSampleParameterCube:'#3d5a8a',ScalarParameter:'#4a7a4a',
 VectorParameter:'#4a7a4a',Custom:'#7a3d6e',Transform:'#6e5a2a',If:'#6e3d3d'};
function el(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||vp).appendChild(e);return e}
const geo={};
const wires=el('g',{});
for(const n of D.nodes){
 const g=el('g',{class:'node',transform:`translate(${n.x},${n.y})`});
 const rows=Math.max(n.pins.length,1)+n.detail.length;
 const h=HEAD+8+rows*ROW;
 el('rect',{class:'body',width:W,height:h},g);
 el('rect',{class:'head',width:W,height:HEAD,fill:colors[n.cls]||'#555'},g);
 const t=el('text',{x:8,y:15},g);t.textContent=n.label.length>34?n.label.slice(0,33)+'…':n.label;
 n.detail.forEach((d,i)=>{const tt=el('text',{class:'d',x:8,y:HEAD+14+i*ROW},g);tt.textContent=d});
 const off=HEAD+14+n.detail.length*ROW;
 n.pins.forEach((p,i)=>{el('circle',{class:'pin',cx:0,cy:off+i*ROW-4,r:4},g);
   const tt=el('text',{class:'d',x:8,y:off+i*ROW},g);tt.textContent=p});
 el('circle',{class:'pin',cx:W,cy:HEAD/2,r:4,fill:'#fff'},g);
 geo[n.id]={x:n.x,y:n.y,h,pinY:(i)=>n.y+off+i*ROW-4};
}
// output node
const outX=60,outY=-40*D.outputs.length;
const og=el('g',{class:'node out',transform:`translate(${outX},${outY})`});
el('rect',{width:200,height:30+D.outputs.length*ROW},og);
const ot=el('text',{x:8,y:18},og);ot.textContent='Material outputs';
D.outputs.forEach((o,i)=>{const t=el('text',{class:'d',x:14,y:40+i*ROW},og);t.textContent=o.name+(o.out?' ← '+o.out:'');
  el('circle',{class:'pin',cx:0,cy:36+i*ROW,r:4},og)});
function wire(x1,y1,x2,y2){const dx=Math.max(60,(x2-x1)/2);
 el('path',{class:'wire',d:`M${x1},${y1} C${x1+dx},${y1} ${x2-dx},${y2} ${x2},${y2}`},wires)}
function lab(x,y,t){if(!t)return;const e=el('text',{x:x+8,y:y-4,class:'d',fill:'#ffd54a'},wires);e.textContent=t;e.setAttribute('style','fill:#e8c35a;font-size:10px')}
for(const n of D.nodes){n.pins.forEach((p,i)=>{const s=n.inputs[p];if(s===undefined)return;const a=geo[s];
 wire(a.x+W,a.y+HEAD/2,n.x,geo[n.id].pinY(i));lab(a.x+W,a.y+HEAD/2,n.outs[p])})}
D.outputs.forEach((o,i)=>{const a=geo[o.src];if(a){wire(a.x+W,a.y+HEAD/2,outX,outY+36+i*ROW);lab(a.x+W,a.y+HEAD/2,o.out)}});
D.constants && Object.keys(D.constants).forEach((k,i)=>{const t=el('text',{class:'d',x:outX+14,y:outY+50+(D.outputs.length+i)*ROW});t.textContent=k+' = '+D.constants[k].map(v=>+v.toFixed(4)).join(', ')});
// pan/zoom
let minx=1e9,miny=1e9,maxx=-1e9,maxy=-1e9;
for(const n of D.nodes){const g=geo[n.id];minx=Math.min(minx,g.x);miny=Math.min(miny,g.y);maxx=Math.max(maxx,g.x+W);maxy=Math.max(maxy,g.y+g.h)}
maxx=Math.max(maxx,outX+220);miny=Math.min(miny,outY);maxy=Math.max(maxy,outY+60+D.outputs.length*ROW);
let sc=Math.min(1,Math.min((innerWidth-40)/(maxx-minx),(innerHeight-190)/(maxy-miny)));
let tx=20-minx*sc,ty=170-miny*sc,drag=null;
function apply(){vp.setAttribute('transform',`translate(${tx},${ty}) scale(${sc})`)}apply();
const S=document.getElementById('s');
S.onmousedown=e=>{drag=[e.clientX-tx,e.clientY-ty]};onmouseup=()=>drag=null;
onmousemove=e=>{if(drag){tx=e.clientX-drag[0];ty=e.clientY-drag[1];apply()}};
S.onwheel=e=>{e.preventDefault();const f=e.deltaY<0?1.1:1/1.1;tx=e.clientX-(e.clientX-tx)*f;ty=e.clientY-(e.clientY-ty)*f;sc*=f;apply()};
</script></body></html>
"""
