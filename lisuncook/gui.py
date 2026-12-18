"""Tkinter front end: pick the Content folder, pick an output folder, press Uncook."""
import os
import queue
import threading
import multiprocessing

from . import exporter
from . import __version__


def main():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    root = tk.Tk()
    root.title("LiS Remastered Uncook %s" % __version__)
    root.geometry("860x600")
    root.minsize(700, 480)

    content = tk.StringVar()
    out = tk.StringVar(value=os.environ.get("LISUNCOOK_OUTPUT", ""))
    gcache = tk.StringVar()
    registry = tk.StringVar()
    v_shaders = tk.BooleanVar(value=True)
    v_hlsl = tk.BooleanVar(value=True)
    v_asm = tk.BooleanVar(value=True)
    v_raw = tk.BooleanVar(value=True)
    v_json = tk.BooleanVar(value=True)
    v_scripts = tk.BooleanVar(value=True)
    v_textures = tk.BooleanVar(value=True)
    v_meshes = tk.BooleanVar(value=True)
    v_glb = tk.BooleanVar(value=True)
    v_full = tk.BooleanVar(value=False)
    v_jobs = tk.IntVar(value=max(1, (os.cpu_count() or 2) - 1))
    _m = os.environ.get("LISUNCOOK_MODE", "uassets").strip().lower()
    v_mode = tk.StringVar(value=_m if _m in ("uassets", "extract", "files") else "uassets")
    v_restored = tk.BooleanVar(value=True)
    # defaults from the settings block in LiSUncook.bat
    env = os.environ.get
    engine = tk.StringVar(value=env("LISUNCOOK_ENGINE", ""))
    project = tk.StringVar(value=env("LISUNCOOK_PROJECT", ""))
    try:
        from . import ue_batch as _ub
        _found = _ub.find_engine()
        if _found:
            engine.set(_found)
    except Exception:
        pass

    frm = ttk.Frame(root, padding=10)
    frm.pack(fill="both", expand=True)
    frm.columnconfigure(1, weight=1)

    def _auto_out(d):
        # uassets mode gets its own folder so files from earlier extraction runs never mix in
        name = "Content_UncookedUAssets" if v_mode.get() == "uassets" else "Content_Uncooked"
        return os.path.join(os.path.dirname(d.rstrip("/\\")), name)

    def pick_content():
        d = filedialog.askdirectory(title="Select the game's Content folder")
        if d:
            content.set(d)
            if not out.get() or out.get().endswith(("Content_Uncooked", "Content_UncookedUAssets")):
                out.set(_auto_out(d))
            caches = exporter.find_global_caches(d)
            if caches and not gcache.get():
                gcache.set(caches[0])
            r = exporter.find_registry(d)
            if r and not registry.get():
                registry.set(r)

    def pick_out():
        d = filedialog.askdirectory(title="Select output folder")
        if d:
            out.set(d)

    def pick_cache():
        f = filedialog.askopenfilename(title="GlobalShaderCache-PCD3D_SM5.bin",
                                       filetypes=[("Global shader cache", "GlobalShaderCache*.bin"), ("All", "*.*")])
        if f:
            gcache.set(f)

    ttk.Label(frm, text="Content folder:").grid(row=0, column=0, sticky="w")
    ttk.Entry(frm, textvariable=content).grid(row=0, column=1, sticky="ew", padx=5)
    ttk.Button(frm, text="Browse...", command=pick_content).grid(row=0, column=2)
    ttk.Label(frm, text="Output folder:").grid(row=1, column=0, sticky="w")
    ttk.Entry(frm, textvariable=out).grid(row=1, column=1, sticky="ew", padx=5)
    ttk.Button(frm, text="Browse...", command=pick_out).grid(row=1, column=2)
    ttk.Label(frm, text="Global shader cache (optional):").grid(row=2, column=0, sticky="w")
    ttk.Entry(frm, textvariable=gcache).grid(row=2, column=1, sticky="ew", padx=5)
    ttk.Button(frm, text="Browse...", command=pick_cache).grid(row=2, column=2)

    def pick_registry():
        f = filedialog.askopenfilename(title="AssetRegistry.bin", filetypes=[("Asset registry", "AssetRegistry.bin"), ("All", "*.*")])
        if f:
            registry.set(f)

    ttk.Label(frm, text="Asset registry (optional):").grid(row=3, column=0, sticky="w")
    ttk.Entry(frm, textvariable=registry).grid(row=3, column=1, sticky="ew", padx=5)
    ttk.Button(frm, text="Browse...", command=pick_registry).grid(row=3, column=2)

    opt = ttk.LabelFrame(frm, text="Extracted files (modes 2 and 3)", padding=6)
    opt.grid(row=4, column=0, columnspan=3, sticky="ew", pady=8)
    for i, (t, v) in enumerate((("Asset JSON (all properties)", v_json), ("Rebuild scripts", v_scripts),
                                ("Shaders", v_shaders), ("HLSL (decompiled)", v_hlsl),
                                ("Assembly", v_asm), ("Raw DXBC", v_raw))):
        ttk.Checkbutton(opt, text=t, variable=v).grid(row=0, column=i, sticky="w", padx=4)
    for i, (t, v) in enumerate((("Textures (.dds + .png/.hdr)", v_textures),
                                ("Meshes & skeletons (.fbx)", v_meshes),
                                (".glb mesh previews", v_glb),
                                ("Redo everything (ignore unchanged)", v_full))):
        ttk.Checkbutton(opt, text=t, variable=v).grid(row=1, column=i, sticky="w", padx=4, pady=(4, 0))
    ttk.Label(opt, text="Worker processes:").grid(row=2, column=0, sticky="w", pady=(6, 0))
    ttk.Spinbox(opt, from_=1, to=64, textvariable=v_jobs, width=5).grid(row=2, column=1, sticky="w", pady=(6, 0))

    rb = ttk.LabelFrame(frm, text="Rebuild into uncooked .uassets (Unreal Engine 4.23)", padding=6)
    rb.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(0, 8))
    rb.columnconfigure(1, weight=1)
    modes = ttk.Frame(rb)
    modes.grid(row=0, column=0, columnspan=3, sticky="w")
    for i, (t, v) in enumerate((("1. Uncooked .uassets only (default)", "uassets"),
                                ("2. Extracted files + uncooked .uassets", "extract"),
                                ("3. Extracted files only (no Unreal)", "files"))):
        ttk.Radiobutton(modes, text=t, value=v, variable=v_mode).grid(row=0, column=i, sticky="w", padx=(0, 12))
    ttk.Checkbutton(rb, text="Also create <Instance>_RestoredGraph materials", variable=v_restored).grid(
        row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def pick_engine():
        d = filedialog.askdirectory(title="Unreal Engine 4.23 folder (e.g. C:/Program Files/Epic Games/UE_4.23)")
        if d:
            engine.set(d)

    def pick_project():
        f = filedialog.askopenfilename(title="Existing .uproject (optional)", filetypes=[("Unreal project", "*.uproject")])
        if f:
            project.set(f)

    ttk.Label(rb, text="Engine:").grid(row=1, column=0, sticky="w")
    ttk.Entry(rb, textvariable=engine).grid(row=1, column=1, sticky="ew", padx=5)
    ttk.Button(rb, text="Browse...", command=pick_engine).grid(row=1, column=2)
    ttk.Label(rb, text="Project (optional):").grid(row=2, column=0, sticky="w")
    ttk.Entry(rb, textvariable=project).grid(row=2, column=1, sticky="ew", padx=5)
    ttk.Button(rb, text="Browse...", command=pick_project).grid(row=2, column=2)

    pb = ttk.Progressbar(frm, mode="determinate")
    pb.grid(row=6, column=0, columnspan=3, sticky="ew")
    status = ttk.Label(frm, text="Select the Content folder of Life is Strange Remastered.")
    status.grid(row=7, column=0, columnspan=3, sticky="w", pady=2)

    logbox = tk.Text(frm, height=16, wrap="none", font=("Consolas", 9))
    logbox.grid(row=8, column=0, columnspan=3, sticky="nsew")
    sb = ttk.Scrollbar(frm, orient="vertical", command=logbox.yview)
    sb.grid(row=8, column=3, sticky="ns")
    logbox.configure(yscrollcommand=sb.set)
    frm.rowconfigure(8, weight=1)

    btns = ttk.Frame(frm)
    btns.grid(row=9, column=0, columnspan=3, sticky="e", pady=6)
    q = queue.Queue()
    state = {"thread": None, "cancel": False}

    def log(msg):
        q.put(("log", msg))

    def progress(done, total):
        q.put(("prog", (done, total)))

    def do_rebuild(o):
        from . import ue_batch
        log("")
        log("=== Rebuilding .uassets in Unreal Engine (this can take several minutes) ===")
        try:
            rc = ue_batch.run(o, engine=engine.get().strip() or None, project=project.get().strip() or None,
                              restored_instances=v_restored.get(), log=log, full=v_full.get())
        except SystemExit as e:
            log(str(e))
            rc = 1
        if rc == 2:
            log("Unreal Engine 4.23 was not found: set the Engine field to your UE_4.23 folder, "
                "then press 'Rebuild existing output'. The uncooked files are complete.")
        else:
            log("Rebuild finished (code %s)." % rc)

    def worker(c, o, opts, extra, rebuild_only=False):
        try:
            if rebuild_only:
                do_rebuild(o)
                q.put(("done", None))
                return
            if v_mode.get() == "uassets":
                from . import pipeline
                mopts = exporter.Options(jobs=opts.jobs, registry=opts.registry, textures=v_textures.get(),
                                         meshes=v_meshes.get(), content_root=c, minimal=True)
                rc = pipeline.run(c, o, mopts, engine=engine.get().strip() or None,
                                  project=project.get().strip() or None, full=v_full.get(),
                                  restored_instances=v_restored.get(), log=log, progress=progress,
                                  cancel=lambda: state["cancel"], extra_files=extra)
                if rc == 2:
                    log("Set the Engine field to your UE_4.23 folder and press the button again.")
                q.put(("done", None))
                return
            s = exporter.run(c, o, opts, log=log, progress=progress,
                             cancel=lambda: state["cancel"], extra_files=extra)
            if v_mode.get() == "extract" and not state["cancel"]:
                if not opts.scripts:
                    log("Rebuild skipped: 'Rebuild scripts' is unticked.")
                else:
                    do_rebuild(o)
            q.put(("done", s))
        except Exception as e:
            import traceback
            q.put(("log", traceback.format_exc()))
            q.put(("done", None))

    def start():
        c, o = content.get().strip(), out.get().strip()
        if not c and not gcache.get().strip():
            messagebox.showerror("Uncook", "Select the Content folder (or a global shader cache).")
            return
        if c and not os.path.isdir(c):
            messagebox.showerror("Uncook", "Content folder does not exist.")
            return
        if not o:
            messagebox.showerror("Uncook", "Select an output folder.")
            return
        opts = exporter.Options(shaders=v_shaders.get(), asm=v_asm.get(), hlsl=v_hlsl.get(),
                                raw=v_raw.get(), scripts=v_scripts.get(), json=v_json.get(),
                                jobs=max(1, v_jobs.get()), registry=registry.get().strip() or None,
                                textures=v_textures.get(), meshes=v_meshes.get(), glb=v_glb.get(),
                                content_root=c or None, incremental=not v_full.get())
        extra = [gcache.get().strip()] if gcache.get().strip() else []
        state["cancel"] = False
        go.configure(state="disabled")
        stop.configure(state="normal")
        logbox.delete("1.0", "end")
        t = threading.Thread(target=worker, args=(c or None, o, opts, extra), daemon=True)
        state["thread"] = t
        t.start()

    def rebuild_only():
        o = out.get().strip()
        if not o or not os.path.isdir(o):
            messagebox.showerror("Rebuild", "Set the Output folder to a previous uncook output first.")
            return
        go.configure(state="disabled")
        logbox.delete("1.0", "end")
        t = threading.Thread(target=worker, args=(None, o, None, [], True), daemon=True)
        state["thread"] = t
        t.start()

    def cancel():
        state["cancel"] = True
        status.configure(text="Cancelling after the current files finish...")

    def open_out():
        o = out.get()
        if o and os.path.isdir(o):
            if os.name == "nt":
                os.startfile(o)
            else:
                import subprocess
                subprocess.Popen(["xdg-open" if os.name == "posix" else "open", o])

    go = ttk.Button(btns, text="Uncook + Rebuild", command=start)
    extract_widgets = [w for w in opt.winfo_children() if isinstance(w, ttk.Checkbutton)]

    def on_mode(*_):
        m = v_mode.get()
        if content.get().strip() and out.get().endswith(("Content_Uncooked", "Content_UncookedUAssets")):
            out.set(_auto_out(content.get().strip()))
        go.configure(text={"uassets": "Uncook to .uassets", "extract": "Uncook + Rebuild"}.get(m, "Uncook"))
        for w in extract_widgets:
            t = str(w.cget("text"))
            if "Redo everything" in t or t.startswith("Textures") or t.startswith("Meshes"):
                continue        # these apply to every mode
            w.configure(state="disabled" if m == "uassets" else "normal")
    v_mode.trace_add("write", on_mode)
    on_mode()
    stop = ttk.Button(btns, text="Cancel", command=cancel, state="disabled")
    ttk.Button(btns, text="Open output", command=open_out).pack(side="right", padx=4)
    ttk.Button(btns, text="Rebuild existing output", command=rebuild_only).pack(side="right", padx=4)
    stop.pack(side="right", padx=4)
    go.pack(side="right", padx=4)

    def pump():
        try:
            while True:
                kind, val = q.get_nowait()
                if kind == "log":
                    logbox.insert("end", val + "\n")
                    logbox.see("end")
                elif kind == "prog":
                    d, t = val
                    pb.configure(maximum=max(t, 1), value=d)
                    status.configure(text="%d / %d packages" % (d, t))
                elif kind == "done":
                    go.configure(state="normal")
                    stop.configure(state="disabled")
                    if val and "packages" in val:
                        status.configure(text="Done: %d packages, %d materials, %d shader files, %d global shaders" % (
                            val["packages"], val["materials"], val["shader_files"], val["global_shaders"]))
                    else:
                        status.configure(text="Finished (see log).")
        except queue.Empty:
            pass
        root.after(100, pump)

    pump()
    root.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
