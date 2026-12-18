"""Batch-run the generated *_rebuild.py scripts inside Unreal Engine (headless) to
produce real, uncooked, editor-openable .uasset files.

    UE4Editor-Cmd.exe <project>.uproject -run=pythonscript -script="<driver.py>"
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

from .rebuild import pystr

DEFAULT_VERSION = "4.23"

UPROJECT = {
    "FileVersion": 3,
    "EngineAssociation": DEFAULT_VERSION,
    "Category": "",
    "Description": "LiS Uncook rebuild project",
    "Plugins": [
        {"Name": "PythonScriptPlugin", "Enabled": True},
        {"Name": "EditorScriptingUtilities", "Enabled": True},
    ],
}


# ---------------------------------------------------------------------------
# locating the engine
def find_engine(hint=None, version=DEFAULT_VERSION):
    """Return the path of UE4Editor-Cmd.exe (or UnrealEditor-Cmd.exe) or None."""
    cands = []
    if hint:
        h = os.path.abspath(hint)
        if os.path.isfile(h):
            base = os.path.dirname(h)
            for n in ("UE4Editor-Cmd.exe", "UnrealEditor-Cmd.exe"):
                if os.path.isfile(os.path.join(base, n)):
                    return os.path.join(base, n)
            return h
        cands.append(h)
    for env in ("UE4_ROOT", "UE_ROOT", "UNREAL_ENGINE_ROOT"):
        if os.environ.get(env):
            cands.append(os.environ[env])
    if sys.platform == "win32":
        try:
            import winreg
            for hive, key in ((winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\EpicGames\Unreal Engine\%s" % version),
                              (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\EpicGames\Unreal Engine\%s" % version)):
                try:
                    with winreg.OpenKey(hive, key) as k:
                        cands.append(winreg.QueryValueEx(k, "InstalledDirectory")[0])
                except OSError:
                    pass
            try:  # source builds registered with UnrealVersionSelector
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"SOFTWARE\Epic Games\Unreal Engine\Builds") as k:
                    i = 0
                    while True:
                        try:
                            _, val, _ = winreg.EnumValue(k, i)
                            cands.append(val)
                            i += 1
                        except OSError:
                            break
            except OSError:
                pass
        except ImportError:
            pass
        for drive in ("C:", "D:", "E:", "F:"):
            for base in (r"\Program Files\Epic Games", r"\Epic Games", r"\Program Files (x86)\Epic Games"):
                cands.append(drive + base + "\\UE_" + version)
    for root in cands:
        for rel in (("Engine", "Binaries", "Win64", "UE4Editor-Cmd.exe"), ("Binaries", "Win64", "UE4Editor-Cmd.exe"),
                    ("Engine", "Binaries", "Win64", "UnrealEditor-Cmd.exe"), ("UE4Editor-Cmd.exe",)):
            p = os.path.join(root, *rel)
            if os.path.isfile(p):
                return p
    return None


def make_project(folder, version=DEFAULT_VERSION):
    """Create (or reuse) a minimal content-only project with the Python plugins enabled."""
    os.makedirs(os.path.join(folder, "Content"), exist_ok=True)
    os.makedirs(os.path.join(folder, "Config"), exist_ok=True)
    up = os.path.join(folder, "LiSRebuild.uproject")
    if not os.path.exists(up):
        d = dict(UPROJECT)
        d["EngineAssociation"] = version
        with open(up, "w") as f:
            json.dump(d, f, indent="\t")
    ini = os.path.join(folder, "Config", "DefaultEngine.ini")
    if not os.path.exists(ini):
        with open(ini, "w") as f:
            f.write("[/Script/EngineSettings.GameMapsSettings]\nEditorStartupMap=\nGameDefaultMap=\n")
    return up


def ensure_plugins(uproject):
    """Make sure an existing project enables the two plugins the scripts need."""
    with open(uproject, "r", encoding="utf-8-sig") as f:
        d = json.load(f)
    plugins = d.setdefault("Plugins", [])
    names = {p.get("Name"): p for p in plugins}
    changed = False
    for n in ("PythonScriptPlugin", "EditorScriptingUtilities"):
        if n not in names:
            plugins.append({"Name": n, "Enabled": True})
            changed = True
        elif not names[n].get("Enabled", False):
            names[n]["Enabled"] = True
            changed = True
    if changed:
        with open(uproject, "w", encoding="utf-8") as f:
            json.dump(d, f, indent="\t")
    return changed


# ---------------------------------------------------------------------------
# collecting and ordering scripts
def collect_scripts(out_dir, restored_instances=True):
    """Return [(kind, asset_path, script, parent_path)] in a safe execution order."""
    mats, restored, insts = [], [], []
    textures, skel_meshes, static_meshes, foliage = [], [], [], []
    for script in glob.glob(os.path.join(out_dir, "**", "*_rebuild.py"), recursive=True):
        base = os.path.basename(script)
        if base.endswith("_cooked_nodes_rebuild.py"):
            continue
        kind = _script_kind(script)
        if kind:
            item = (kind, _asset_from_script(script), script, None)
            {"texture": textures, "skeletalmesh": skel_meshes, "staticmesh": static_meshes,
             "foliagetype": foliage}.get(kind, []).append(item)
            continue
        if base.endswith("_restored_graph_rebuild.py"):
            if restored_instances:
                stem = script[:-len("_restored_graph_rebuild.py")]
                info = _material_json(stem)
                restored.append(("restored", _asset_from_script(script), script, None))
            continue
        stem = script[:-len("_rebuild.py")]
        info = _material_json(stem)
        if not info.get("Package"):
            info["Package"] = _asset_from_script(script)
        cls = info.get("Class")
        if not cls:
            # no JSON dump (uassets-only mode): read class and parent from the script itself
            with open(script, encoding="utf-8") as f:
                src = f.read()
            cls = "MaterialInstanceConstant" if "MaterialInstanceConstant" in src else "Material"
            pm = re.search(r"^parent = unreal\.load_asset\((u'.*?')\)", src, re.M)
            if pm and not info.get("Parent"):
                import ast
                info["Parent"] = ast.literal_eval(pm.group(1))
        if cls == "Material":
            mats.append(("material", info.get("Package"), script, None))
        elif cls:
            insts.append(("instance", info.get("Package"), script, _obj_path(info.get("Parent"))))
    # instances whose parent is another instance must run after it
    order, done = [], set(p for _, p, _, _ in mats)
    pending = list(insts)
    for _ in range(len(pending) + 1):
        nxt = []
        for it in pending:
            if it[3] in {p for _, p, _, _ in pending if p != it[1]}:
                nxt.append(it)
            else:
                order.append(it)
        if len(nxt) == len(pending):
            order += nxt
            break
        pending = nxt
        if not pending:
            break
    return (sorted(textures, key=lambda t: t[2]) + sorted(mats, key=lambda t: t[2])
            + sorted(restored, key=lambda t: t[2]) + order
            + sorted(skel_meshes, key=lambda t: t[2]) + sorted(static_meshes, key=lambda t: t[2])
            + sorted(foliage, key=lambda t: t[2]))


def _script_kind(script):
    """Texture / mesh import scripts carry a '# LISUNCOOK-KIND: ...' marker in their first lines."""
    try:
        with open(script, encoding="utf-8") as f:
            for _ in range(3):
                m = re.match(r"^# LISUNCOOK-KIND: (\w+)", f.readline())
                if m:
                    return m.group(1)
    except OSError:
        pass
    return None


def _asset_from_script(script):
    """Read the asset path a rebuild script creates (fallback when JSON dumps were skipped)."""
    import ast
    try:
        with open(script, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^path, name = (u'.*?'), (u'.*?')\s*$", line)
                if m:
                    return ast.literal_eval(m.group(1)) + "/" + ast.literal_eval(m.group(2))
    except Exception:
        pass
    return None


def _material_json(stem):
    for cand in (stem + ".material.json", stem + ".json"):
        if os.path.exists(cand):
            try:
                with open(cand, encoding="utf-8") as f:
                    d = json.load(f)
            except Exception:
                continue
            if "Class" in d:
                return {"Class": d.get("Class"), "Package": _package_of(stem, d),
                        "Parent": (d.get("Properties") or {}).get("Parent")}
            if "Exports" in d:
                top = [e for e in d["Exports"] if not e.get("Outer")]
                if top:
                    return {"Class": top[0]["Class"], "Package": d.get("Package"),
                            "Parent": (top[0].get("Properties") or {}).get("Parent")}
    return {}


def _package_of(stem, d):
    pkg_json = os.path.join(os.path.dirname(stem), os.path.basename(stem) + ".json")
    if os.path.exists(pkg_json):
        try:
            with open(pkg_json, encoding="utf-8") as f:
                return json.load(f).get("Package")
        except Exception:
            pass
    return None


def _obj_path(ref):
    if not isinstance(ref, str):
        return None
    m = re.match(r"^\w+'(.*)'$", ref)
    p = m.group(1) if m else ref
    return p.split(".")[0]


# ---------------------------------------------------------------------------
DRIVER = r'''# -*- coding: utf-8 -*-
# LiS Uncook batch driver - runs inside Unreal Engine (Python 2.7 in UE 4.23, Python 3 later)
import json
import time
import traceback
import unreal

JOBS = %(jobs)s
BATCH = %(batch)s
REPORT = %(report)s
FIX_PARENTS = %(fix_parents)s

results = []
eal = unreal.EditorAssetLibrary
_live = open(REPORT + "l", "a")        # one JSON line per finished asset, so a crash loses nothing
_t0 = time.time()


def _run(kind, asset, script):
    ns = {"__name__": "__lisuncook_rebuild__", "__file__": script}
    rec = {"kind": kind, "asset": asset, "script": script, "ok": False, "manual": [], "error": None}
    n = len(results) + 1
    el = time.time() - _t0
    eta = ""
    if n > 5:
        eta = ", about %%d min left in this batch" %% max(1, int(el / (n - 1) * (len(JOBS) - n + 1) / 60))
    unreal.log("LiSUncook: %%s[%%d/%%d] %%s %%s%%s" %% (BATCH, n, len(JOBS), kind, asset or script, eta))
    try:
        f = open(script, "rb")
        try:
            src = f.read()
        finally:
            f.close()
        code = compile(src, script, "exec")
        exec(code, ns)
        rec["ok"] = True
        rec["manual"] = list(ns.get("_MANUAL", []))
    except Exception:
        rec["error"] = traceback.format_exc()
        unreal.log_error("LiSUncook batch: FAILED %%s\n%%s" %% (script, rec["error"]))
    results.append(rec)
    return rec


def _record(rec):
    _live.write(json.dumps(rec, ensure_ascii=True) + "\n")
    _live.flush()


def _fix_parent(asset):
    """Instance whose parent was not rebuilt -> use its own restored graph material."""
    if not asset or not eal.does_asset_exist(asset):
        return None
    mi = eal.load_asset(asset)
    try:
        parent = mi.get_editor_property("parent")
    except Exception:
        return None
    if parent is not None:
        return None
    restored = asset + "_RestoredGraph"
    if not eal.does_asset_exist(restored):
        return None
    mat = eal.load_asset(restored)
    mel = unreal.MaterialEditingLibrary
    if hasattr(mel, "set_material_instance_parent"):
        mel.set_material_instance_parent(mi, mat)
    else:
        mi.set_editor_property("parent", mat)
    mel.update_material_instance(mi)
    eal.save_loaded_asset(mi)
    unreal.log_warning("LiSUncook batch: %%s had no parent in this project; now parented to %%s" %% (asset, restored))
    return restored


for kind, asset, script in JOBS:
    rec = _run(kind, asset, script)
    if kind == "instance" and rec["ok"] and FIX_PARENTS:
        try:
            fixed = _fix_parent(asset)
            if fixed:
                rec["reparented_to"] = fixed
        except Exception:
            rec["reparent_error"] = traceback.format_exc()
    _record(rec)
    if len(results) %% 50 == 0:
        try:
            unreal.SystemLibrary.collect_garbage()
        except Exception:
            pass

try:
    eal.save_directory("/Game", only_if_is_dirty=True, recursive=True)
except Exception:
    pass

_live.close()
f = open(REPORT, "w")
try:
    f.write(json.dumps(results, indent=1, ensure_ascii=True))
finally:
    f.close()
unreal.log("LiSUncook batch: done, %%d scripts, %%d failed" %% (len(results), len([r for r in results if not r["ok"]])))
'''


def write_driver(out_dir, jobs, fix_parents=True, tag="", batch_label=""):
    path = os.path.join(out_dir, "_lisuncook_batch_driver%s.py" % tag)
    report = os.path.join(out_dir, "_rebuild_report%s.json" % tag)
    jl = "[\n" + "".join("    (%s, %s, %s),\n" % (pystr(k), pystr(a or ""), pystr(os.path.abspath(s)))
                         for k, a, s, _ in jobs) + "]"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(DRIVER % {"jobs": jl, "report": pystr(os.path.abspath(report)),
                          "fix_parents": "True" if fix_parents else "False", "batch": pystr(batch_label)})
    try:
        os.remove(report + "l")
    except OSError:
        pass
    return path, report


def _quote(a):
    return '"%s"' % a if (" " in a or "\t" in a) else a


def build_command(editor, uproject, driver, gui=False):
    if gui:
        exe = editor.replace("-Cmd.exe", ".exe") if editor.endswith("-Cmd.exe") else editor
        return "%s %s -ExecutePythonScript=\"%s\"" % (_quote(exe), _quote(uproject), driver)
    return ("%s %s -run=pythonscript -script=\"%s\" -unattended -nopause -nosplash -nullrhi -nosound "
            "-NoLoadingScreen -stdout -FullStdOutLogOutput" % (_quote(editor), _quote(uproject), driver))


def _ram_gb():
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2.0 ** 30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2.0 ** 30
    except Exception:
        return 16.0


BATCH_SIZE = 800              # assets per Unreal process; later batches start fresh (memory) and resume cleanly
PARALLEL_MIN_JOBS = 300        # below this one Unreal process is faster (each start costs ~30-60 s)


def auto_workers(njobs):
    """Number of Unreal processes to run side by side (each needs ~5 GB RAM and ~4 cores)."""
    if njobs < PARALLEL_MIN_JOBS:
        return 1
    cpu = os.cpu_count() or 4
    return max(1, min(6, cpu // 4, int(_ram_gb() // 5)))


def _skeleton_of(script):
    try:
        with open(script, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^SKELETON = (u'.*'|None)\s*$", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return None


def _shard(groups, n):
    """Distribute job groups (lists kept together, in order) over n shards, largest first."""
    shards = [[] for _ in range(n)]
    for g in sorted(groups, key=len, reverse=True):
        min(shards, key=len).extend(g)
    return [s for s in shards if s]


def plan_phases(jobs, workers):
    """[(phase name, [job list per Unreal process])]. One process: everything in the safe order.
    Several: textures -> materials -> instances -> meshes, each phase split across processes so that
    nothing depends on an asset another process is still writing."""
    if workers <= 1:
        return [("all", [jobs])]
    by = {}
    for j in jobs:
        by.setdefault(j[0], []).append(j)
    phases = []
    phases.append(("textures", [[j] for j in by.get("texture", [])]))
    phases.append(("materials", [[j] for j in by.get("material", []) + by.get("restored", [])]))
    # instances: keep each parent chain in one process, in order
    insts = by.get("instance", [])
    paths = {j[1] for j in insts}
    parent = {j[1]: j[3] for j in insts}

    def root(a):
        seen = set()
        while parent.get(a) in paths and a not in seen:
            seen.add(a)
            a = parent[a]
        return a
    fam = {}
    for j in insts:
        fam.setdefault(root(j[1]), []).append(j)
    phases.append(("instances", list(fam.values())))
    # meshes: all meshes of one skeleton in one process (the first one creates the skeleton)
    skel = {}
    for j in by.get("skeletalmesh", []):
        skel.setdefault(_skeleton_of(j[2]) or j[2], []).append(j)
    phases.append(("meshes", list(skel.values()) + [[j] for j in by.get("staticmesh", [])]))
    phases.append(("foliage", [[j] for j in by.get("foliagetype", [])]))
    out = []
    for name, groups in phases:
        n = sum(len(g) for g in groups)
        if not n:
            continue
        w = workers if n >= 40 else 1
        out.append((name, _shard(groups, w)))
    return out


def _asset_file(content, asset):
    if not asset or not asset.startswith("/Game/"):
        return None
    return os.path.join(content, *asset[len("/Game/"):].split("/")) + ".uasset"


def _script_sig(script):
    try:
        st = os.stat(script)
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def _load_manifest(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def run(out_dir, engine=None, project=None, version=DEFAULT_VERSION, restored_instances=True,
        fix_parents=True, gui=False, dry_run=False, log=print, full=False, workers=None):
    import threading
    out_dir = os.path.abspath(out_dir)
    if not os.path.isdir(out_dir):
        raise SystemExit("Uncooked output folder not found: %s" % out_dir)
    jobs = collect_scripts(out_dir, restored_instances)
    if not jobs:
        raise SystemExit("No *_rebuild.py scripts in %s - run the uncook step first (without --no-scripts)." % out_dir)
    editor = find_engine(engine, version)
    if project:
        uproject = os.path.abspath(project)
        if os.path.isdir(uproject):
            ups = glob.glob(os.path.join(uproject, "*.uproject"))
            uproject = ups[0] if ups else make_project(uproject, version)
        if ensure_plugins(uproject):
            log("Enabled PythonScriptPlugin + EditorScriptingUtilities in %s" % uproject)
    else:
        uproject = make_project(os.path.join(out_dir, "_RebuildProject"), version)
    content = os.path.join(os.path.dirname(uproject), "Content")
    man_path = os.path.join(out_dir, "_rebuild_manifest.json")
    manifest = _load_manifest(man_path)
    done_before = manifest.get(os.path.abspath(uproject), {})
    todo = []
    for j in jobs:
        f = _asset_file(content, j[1])
        rec = done_before.get(os.path.abspath(j[2]))
        if not full and f and os.path.exists(f):
            if rec and rec == _script_sig(j[2]):
                continue
            try:      # saved after its script was written -> done by an earlier (maybe interrupted) run
                if os.path.getmtime(f) >= os.path.getmtime(j[2]):
                    continue
            except OSError:
                pass
        todo.append(j)
    counts = {}
    for k, _, _, _ in todo:
        counts[k] = counts.get(k, 0) + 1
    log("Rebuild plan: %s" % (", ".join("%d %s" % (v, k) for k, v in sorted(counts.items())) or "nothing"))
    if len(todo) < len(jobs):
        log("Skipping %d assets already rebuilt and unchanged (use --full to redo them)" % (len(jobs) - len(todo)))
    log("Project : %s" % uproject)
    if not todo:
        log("Everything is up to date.")
        return 0
    if gui:
        workers = 1
    nw = workers if workers else auto_workers(len(todo))
    phases = plan_phases(todo, nw)
    if nw > 1:
        log("Unreal processes: up to %d in parallel (%s)" % (
            nw, ", ".join("%s x%d" % (n, len(sh)) for n, sh in phases)))
    if editor is None:
        log("Unreal Engine %s was not found. Pass --engine \"C:\\Program Files\\Epic Games\\UE_%s\" "
            "(the engine folder or UE4Editor-Cmd.exe)." % (version, version))
        if not dry_run:
            return 2
        editor = "UE4Editor-Cmd.exe"
    # remove stale per-shard files from earlier runs
    for f in glob.glob(os.path.join(out_dir, "_lisuncook_batch_driver*.py")) + \
            glob.glob(os.path.join(out_dir, "_rebuild_report_*.json")):
        try:
            os.remove(f)
        except OSError:
            pass
    plans = []
    nbatches = 0
    for pi, (name, shards) in enumerate(phases):
        runs = []
        for si, sh in enumerate(shards):
            chunks = [sh[i:i + BATCH_SIZE] for i in range(0, len(sh), BATCH_SIZE)]
            seq = []
            for ci, ch in enumerate(chunks):
                single = len(phases) == 1 and len(shards) == 1 and len(chunks) == 1
                tag = "" if single else "_%d_%s_%d_%d" % (pi + 1, name, si + 1, ci + 1)
                label = "" if single else "batch %d/%d%s: " % (
                    ci + 1, len(chunks), (", process %d" % (si + 1)) if len(shards) > 1 else "")
                driver, report = write_driver(out_dir, ch, fix_parents, tag, label)
                seq.append((driver, report, tag, ch))
            nbatches += len(seq)
            runs.append(seq)
        plans.append((name, runs))
    if nbatches > 1:
        log("Unreal runs in %d batches of up to %d assets; if it is interrupted, the next run continues "
            "where it stopped." % (nbatches, BATCH_SIZE))
    log("Command : %s" % build_command(editor, uproject, plans[0][1][0][0][0], gui))
    if dry_run:
        log("(dry run - nothing executed)")
        return 0
    lock = threading.Lock()
    t0 = time.time()
    results = []
    rcs = []
    stopped = []

    def launch(driver, report, tag):
        if os.path.exists(report):
            os.remove(report)
        logfile = os.path.join(out_dir, "_rebuild_unreal%s.log" % tag)
        cmd = build_command(editor, uproject, driver, gui)
        with lock:
            log("Starting Unreal%s (loading the editor takes a minute or two)..." % (
                (" [%s]" % tag.strip("_")) if tag else ""))
        with open(logfile, "w", encoding="utf-8", errors="replace") as lf:
            args = cmd if sys.platform == "win32" else __import__("shlex").split(cmd)
            proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, shell=False,
                                    universal_newlines=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                lf.write(line)
                # our own progress lines and real errors only (not e.g. "Failed to load 'aqProf.dll'
                # (GetLastError=126)", which every Unreal start prints and is harmless)
                if "LiSUncook" in line or ": Error:" in line:
                    with lock:
                        log(line.rstrip().split("LogPython: ", 1)[-1])
            rc = proc.wait()
        got = None
        if os.path.exists(report):
            with open(report) as f:
                got = json.load(f)
        elif os.path.exists(report + "l"):
            got = []
            with open(report + "l") as f:
                for ln in f:
                    try:
                        got.append(json.loads(ln))
                    except ValueError:
                        pass
        with lock:
            rcs.append(rc)
            if got is None:
                log("No rebuild report from %s - see %s (is Python enabled in the project?)" % (driver, logfile))
            else:
                results.extend(got)
                if not os.path.exists(report):
                    log("Unreal stopped early (exit code %s) after %d asset(s); see %s" % (rc, len(got), logfile))
        return got is not None and os.path.exists(report)

    def run_sequence(seq):
        for driver, report, tag, ch in seq:
            if not launch(driver, report, tag):
                stopped.append(tag)
                break          # Unreal crashed: stop this sequence; the next run resumes from here

    for name, runs in plans:
        if len(plans) > 1:
            log("--- phase: %s (%d asset(s), %d process(es)) ---" % (
                name, sum(len(c[3]) for seq in runs for c in seq), len(runs)))
        threads = [threading.Thread(target=run_sequence, args=(seq,)) for seq in runs]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    log("Unreal finished after %.0fs (logs: _rebuild_unreal*.log)" % (time.time() - t0))
    if not results:
        return max(rcs or [3]) or 3
    # remember what was rebuilt
    rec = manifest.setdefault(os.path.abspath(uproject), {})
    for r in results:
        if r["ok"]:
            rec[os.path.abspath(r["script"])] = _script_sig(r["script"])
        else:
            rec.pop(os.path.abspath(r["script"]), None)
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    with open(os.path.join(out_dir, "_rebuild_report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    manual = [(r["asset"], m) for r in results for m in r.get("manual", [])]
    log("")
    log("Rebuilt %d/%d assets into %s" % (len(ok), len(results), content))
    for r in results:
        if r.get("reparented_to"):
            log("  %s -> parent set to %s (original parent not available)" % (r["asset"], r["reparented_to"]))
    for r in bad:
        log("  FAILED %s: %s" % (r["asset"] or r["script"], (r["error"] or "").strip().splitlines()[-1:]))
    if manual:
        log("Manual steps left:")
        for a, m in manual:
            log("  %s: %s" % (a, m))
    if stopped:
        log("Unreal stopped before finishing. Run again to continue: finished assets are skipped.")
        return 4
    return 0 if not bad else 1
