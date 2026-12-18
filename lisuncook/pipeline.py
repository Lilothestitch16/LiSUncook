"""'Uncooked .uassets only' mode: cooked game files in, uncooked .uassets out.

The uncook step writes just what the Unreal rebuild imports (rebuild scripts, .fbx, .png/.hdr) into a
temporary work folder, Unreal 4.23 rebuilds the assets into <output>/Content, and the work folder is
deleted afterwards. Nothing else (.dds, .json, shaders, .asm/.dxbc/.hlsl, .html previews) is kept.

<output> itself becomes a UE 4.23 project (LiSRebuild.uproject) unless another project is given.
"""
import glob
import json
import os
import re
import shutil
import time

from . import exporter, ue_batch

WORK = ".lisuncook_work"          # hidden, temporary; always removed at the end of a run
STATE = "_lisuncook_state.json"
LOGS = "_LiSUncook_logs"


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _hide(path):
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetFileAttributesW(str(path), 0x2)   # FILE_ATTRIBUTE_HIDDEN
        except Exception:
            pass


def warn_old_extraction(out, log=print):
    """Earlier versions (or --mode extract/files) wrote .dds/.png/.json/shader files into the output folder.
    They are not deleted automatically - just pointed out."""
    if os.path.exists(os.path.join(out, "_uncook_report.json")) or os.path.isdir(os.path.join(out, "_LiSUncook_work")):
        log("NOTE: %s still contains files extracted by an earlier run (.dds/.png/.json/shaders...).\n"
            "      This run does not create them; delete that folder (or use a new output folder) if you "
            "don't need them." % out)


def run(content, out, opts, engine=None, project=None, version=ue_batch.DEFAULT_VERSION, workers=None,
        full=False, keep_work=False, restored_instances=True, fix_parents=True, log=print,
        progress=None, cancel=None, extra_files=()):
    """Returns 0 ok, 1 some assets failed, 2 Unreal not found, 3 cancelled, 4 Unreal stopped early (resumable)."""
    t0 = time.time()
    if ue_batch.find_engine(engine, version) is None:
        log("Unreal Engine %s was not found, and it is needed to make uncooked .uassets.\n"
            "Set UE_ENGINE in LiSUncook.bat, the Engine field in the window, or pass --engine "
            "\"C:\\Program Files\\Epic Games\\UE_%s\".\n"
            "To only extract files without Unreal, use MODE=files (or --mode files)." % (version, version))
        return 2
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, WORK)
    if project:
        uproject = os.path.abspath(project)
        if os.path.isdir(uproject):
            ups = glob.glob(os.path.join(uproject, "*.uproject"))
            uproject = ups[0] if ups else ue_batch.make_project(uproject, version)
    else:
        uproject = ue_batch.make_project(out, version)
    proj_content = os.path.join(os.path.dirname(uproject), "Content")
    state_path = os.path.join(out, STATE)
    state = _load(state_path)
    done = state.setdefault(os.path.abspath(uproject), {})

    opts.minimal = True
    opts.shaders = opts.asm = opts.hlsl = opts.raw = opts.json = opts.glb = False
    opts.scripts = True

    def asset_file(a):
        return os.path.join(proj_content, *a[len("/Game/"):].split("/")) + ".uasset" if a.startswith("/Game/") else None

    def skip_check(path, rel):
        if full:
            return None
        r = done.get(rel)
        if not r or r.get("src_sig") != exporter._src_sig(path) or r.get("opts_sig") != exporter._opts_sig(opts) \
                or exporter.outdated(r):
            return None
        files = [asset_file(a) for a in r.get("assets", [])]
        if all(f and os.path.exists(f) for f in files):
            return {"ok": True, "classes": r.get("classes", []), "shaders": 0, "materials": 0, "error": None,
                    "assets": r.get("assets", [])}
        return None

    warn_old_extraction(out, log)
    if os.path.isdir(work) and (full or not os.path.exists(os.path.join(work, "_uncook_report.json"))):
        shutil.rmtree(work, ignore_errors=True)
    elif os.path.isdir(work):
        log("Continuing an interrupted run: packages already uncooked in %s are reused" % work)
    os.makedirs(work, exist_ok=True)
    _hide(work)
    log("Mode: uncooked .uassets only -> %s" % proj_content)
    summary = exporter.run(content, work, opts, log=log, progress=progress, cancel=cancel,
                           extra_files=extra_files, skip_check=skip_check)
    if cancel and cancel():
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
        log("Cancelled.")
        return 3
    fresh = [r for r in summary.get("files", []) if not r.get("in_project")]
    if not fresh:
        log("Nothing changed since the last run - all uncooked .uassets are up to date in %s" % proj_content)
        shutil.rmtree(work, ignore_errors=True)
        return 0

    log("")
    log("=== Rebuilding into uncooked .uassets (Unreal Engine %s) ===" % version)
    try:
        rc = ue_batch.run(work, engine=engine, project=uproject, version=version,
                          restored_instances=restored_instances, fix_parents=fix_parents, log=log,
                          full=full, workers=workers)
    except SystemExit as e:
        log(str(e))
        rc = 3
    # remember packages whose every asset now exists in the project
    for r in fresh:
        assets = r.get("assets") or []
        if r.get("ok") and all(asset_file(a) and os.path.exists(asset_file(a)) for a in assets):
            done[r["file"]] = {"src_sig": r.get("src_sig"), "opts_sig": r.get("opts_sig"), "format": r.get("format"),
                               "assets": assets, "classes": r.get("classes", [])}
        else:
            done.pop(r["file"], None)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f)
    # keep the logs and reports, drop everything else
    logs = os.path.join(out, LOGS)
    os.makedirs(logs, exist_ok=True)
    for f in glob.glob(os.path.join(work, "_rebuild_*.json")) + glob.glob(os.path.join(work, "_rebuild_unreal*.log")) \
            + glob.glob(os.path.join(work, "_uncook_report.json")):
        shutil.copy2(f, logs)
    for f in glob.glob(os.path.join(work, "**", "*.error.txt"), recursive=True):
        dst = os.path.join(logs, "errors", os.path.relpath(f, work))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(f, dst)
    # files that remaining manual steps need (e.g. extra LOD .fbx files UE 4.23 can't import by script)
    report = _load(os.path.join(work, "_rebuild_report.json")) or []
    keep_dir = os.path.join(out, "_LiSUncook_manual")
    kept = 0
    for r in report if isinstance(report, list) else []:
        for m in r.get("manual", []):
            mm = re.search(r"from (\S+\.fbx)", m)
            if mm and r.get("script"):
                src = os.path.join(os.path.dirname(r["script"]), mm.group(1))
                if os.path.exists(src):
                    dst = os.path.join(keep_dir, *(r.get("asset") or "").strip("/").split("/")[:-1] + [mm.group(1)])
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
                    kept += 1
    if kept:
        log("%d file(s) needed for the manual steps above were kept in %s" % (kept, keep_dir))
    if rc == 2:
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
        log("Unreal Engine %s was not found, so nothing was rebuilt. Set the engine (UE_ENGINE in "
            "LiSUncook.bat, the Engine field, or --engine) and run again." % version)
        return 2
    if keep_work:
        log("Work folder kept (--keep-work): %s" % work)
    elif rc == 4:
        log("The prepared files stay in the hidden folder %s so the next run continues without uncooking "
            "again; it is removed once everything is rebuilt." % work)
        return 4
    else:
        shutil.rmtree(work, ignore_errors=True)
        log("Removed the temporary work folder. Logs and reports: %s" % logs)
    if rc != 0:
        log("Some assets failed - see %s (they are retried on the next run)" % logs)
    n = sum(1 for _ in glob.iglob(os.path.join(proj_content, "**", "*.uasset"), recursive=True))
    log("Done in %.0fs. %d uncooked .uasset files in %s" % (time.time() - t0, n, proj_content))
    log("Open %s in Unreal Engine %s to use them." % (uproject, version))
    return rc
