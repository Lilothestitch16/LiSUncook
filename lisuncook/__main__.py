"""Command line:  python -m lisuncook [Content folder] [-o OUT] [options]
With no arguments the GUI opens."""
import argparse
import multiprocessing
import os
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        from .gui import main as gui_main
        return gui_main()
    if argv[0].lower() == "rebuild":
        return rebuild_main(argv[1:])
    from . import exporter
    ap = argparse.ArgumentParser(prog="lisuncook",
                                 epilog="Rebuild uncooked .uassets from an existing output folder:  lisuncook rebuild <output folder> [--engine PATH] [--project PATH]",
                                 description="Uncook Life is Strange Remastered .uasset files. Default mode 'uassets': "
                                             "rebuild them into uncooked .uassets in Unreal Engine 4.23 and keep "
                                             "nothing else. Mode 'extract' also keeps the extracted files "
                                             "(.dds/.png/.fbx/.json/shaders...), mode 'files' only extracts.")
    ap.add_argument("content", nargs="?", help="the game's Content folder (extracted from the .pak files)")
    ap.add_argument("-o", "--out", help="output folder (default: <Content>_Uncooked). In 'uassets' mode it "
                                         "becomes a UE 4.23 project whose Content folder holds the .uassets")
    ap.add_argument("-m", "--mode", choices=("uassets", "extract", "files"), default=None,
                    help="uassets (default): only uncooked .uassets; extract: extracted files + .uassets; "
                         "files: extracted files only (no Unreal)")
    ap.add_argument("--keep-work", action="store_true",
                    help="uassets mode: keep the temporary work folder (scripts, .fbx, .png) after rebuilding")
    ap.add_argument("-g", "--global-cache", action="append", default=[],
                    help="GlobalShaderCache-PCD3D_SM5.bin to decompile (auto-detected next to Content)")
    ap.add_argument("-f", "--file", action="append", default=[], help="extra individual .uasset files")
    ap.add_argument("-j", "--jobs", type=int, default=None, help="worker processes")
    ap.add_argument("-r", "--registry", help="AssetRegistry.bin (auto-detected next to the Content folder)")
    ap.add_argument("--no-shaders", action="store_true")
    ap.add_argument("--no-hlsl", action="store_true")
    ap.add_argument("--no-asm", action="store_true")
    ap.add_argument("--no-raw", action="store_true", help="don't write raw .dxbc files")
    ap.add_argument("--no-json", action="store_true")
    ap.add_argument("--no-scripts", action="store_true")
    ap.add_argument("--no-textures", action="store_true", help="don't export textures (.dds/.png/.hdr)")
    ap.add_argument("--no-meshes", action="store_true", help="don't export skeletal/static meshes and skeletons (.fbx)")
    ap.add_argument("--no-glb", action="store_true", help="don't write the extra .glb preview of each mesh")
    _rebuild_args(ap, with_folder=False)
    ap.add_argument("--rebuild", action="store_true", help=argparse.SUPPRESS)   # default since 1.6
    ap.add_argument("--no-rebuild", action="store_true",
                    help="only uncook; don't run the rebuild scripts in Unreal afterwards")
    a = ap.parse_args(argv)
    if a.rebuild:
        a.no_rebuild = False          # an explicit --rebuild wins over the .bat setting
    if a.rebuild and a.no_scripts:
        ap.error("--rebuild needs the rebuild scripts (remove --no-scripts)")
    if not a.content and not a.global_cache and not a.file:
        ap.error("give a Content folder, --global-cache or --file")
    mode = a.mode
    if mode == "uassets" and (a.no_rebuild or a.no_scripts):
        mode = "files"                # an explicit --no-rebuild wins over the .bat setting
    elif mode == "files" and a.rebuild:
        mode = "extract"
    if mode is None:
        # older switches imply the extraction modes
        extract_flags = (a.no_shaders or a.no_hlsl or a.no_asm or a.no_raw or a.no_json or a.no_glb)
        mode = "files" if (a.no_rebuild or a.no_scripts) else ("extract" if extract_flags else "uassets")
    if a.out:
        out = a.out
    elif mode == "uassets":
        # a folder of its own, so files from earlier extraction runs (<Content>_Uncooked) never mix in
        out = (a.content.rstrip("/\\") + "_UncookedUAssets") if a.content else "UncookedUAssets"
    else:
        out = (a.content.rstrip("/\\") + "_Uncooked") if a.content else "Uncooked"
    print("LiS Uncook %s - mode: %s -> %s" % (__import__("lisuncook").__version__, mode, os.path.abspath(out)))
    if mode == "uassets":
        if a.no_scripts:
            ap.error("'uassets' mode needs the rebuild scripts (remove --no-scripts)")
        from . import pipeline
        opts = exporter.Options(jobs=a.jobs, registry=a.registry, textures=not a.no_textures,
                                meshes=not a.no_meshes, content_root=a.content, minimal=True)
        return pipeline.run(a.content, out, opts, engine=a.engine, project=a.project, version=a.ue_version,
                            workers=a.ue_workers, full=a.full, keep_work=a.keep_work,
                            restored_instances=not a.no_restored_instances,
                            fix_parents=not a.keep_missing_parents, extra_files=a.global_cache + a.file)
    if mode == "files":
        a.no_rebuild = True
    opts = exporter.Options(shaders=not a.no_shaders, hlsl=not a.no_hlsl, asm=not a.no_asm,
                            raw=not a.no_raw, json=not a.no_json, scripts=not a.no_scripts, jobs=a.jobs,
                            registry=a.registry, textures=not a.no_textures, meshes=not a.no_meshes,
                            glb=not a.no_glb, content_root=a.content, incremental=not a.full)
    s = exporter.run(a.content, out, opts, extra_files=a.global_cache + a.file)
    rc = 0 if s["failed"] == 0 else 1
    if a.no_rebuild or a.no_scripts:
        return rc
    print("")
    print("=== Rebuilding into uncooked .uassets (use --no-rebuild to skip) ===")
    try:
        r = _do_rebuild(out, a)
    except SystemExit as e:
        print(e)
        r = 2
    if r == 2 and not a.rebuild and not a.engine:
        print("Uncooking finished; the rebuild was skipped because Unreal Engine %s was not found.\n"
              "Run it later with:  LiSUncook.bat rebuild \"%s\" --engine \"<UE folder>\"" % (a.ue_version, out))
        return rc
    return max(rc, r)


def _rebuild_args(ap, with_folder=True):
    if with_folder:
        ap.add_argument("folder", help="output folder of a previous uncook run (contains the *_rebuild.py scripts)")
    g = ap.add_argument_group("rebuild into .uassets (Unreal Engine)")
    g.add_argument("--engine", help="Unreal Engine folder or UE4Editor-Cmd.exe (default: auto-detect UE 4.23)")
    g.add_argument("--ue-version", default="4.23", help="engine version to auto-detect (default 4.23)")
    g.add_argument("--project", help="existing .uproject (or folder) to rebuild into; default: a new project "
                                     "in <output>\\_RebuildProject")
    g.add_argument("--no-restored-instances", action="store_true",
                   help="don't create the <Instance>_RestoredGraph materials")
    g.add_argument("--keep-missing-parents", action="store_true",
                   help="don't re-parent instances whose parent material is not in the project")
    g.add_argument("--editor-gui", action="store_true",
                   help="run in the full editor window (-ExecutePythonScript) instead of headless")
    g.add_argument("--dry-run", action="store_true", help="only print what would be run")
    g.add_argument("--ue-workers", type=int, default=None,
                   help="Unreal processes to run side by side (default: automatic - 1 for small jobs, "
                        "more for big ones depending on cores and RAM)")
    ap.add_argument("--full", action="store_true",
                    help="redo everything: by default packages unchanged since the last run into the same "
                         "output folder are skipped, and so are assets that were already rebuilt")


def _do_rebuild(folder, a):
    from . import ue_batch
    return ue_batch.run(folder, engine=a.engine, project=a.project, version=a.ue_version,
                        restored_instances=not a.no_restored_instances, fix_parents=not a.keep_missing_parents,
                        gui=a.editor_gui, dry_run=a.dry_run, full=a.full, workers=a.ue_workers)


def rebuild_main(argv):
    ap = argparse.ArgumentParser(prog="lisuncook rebuild",
                                 description="Run the generated *_rebuild.py scripts in Unreal Engine (headless) "
                                             "and save real, uncooked .uasset files.")
    _rebuild_args(ap)
    a, unknown = ap.parse_known_args(argv)
    if unknown:
        print("(ignoring options that only apply to uncooking: %s)" % " ".join(unknown))
    return _do_rebuild(a.folder, a)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
