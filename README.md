# LiS Uncook 1.9.3

Turns the cooked game files of **Life is Strange Remastered** (Unreal Engine 4, PC) back into **uncooked `.uasset` files** that open and can be edited in **Unreal Engine 4.23**. It can also extract everything as ordinary files: textures, meshes, decompiled shaders and material node graphs.

* **Materials and material instances**, with their node graphs rebuilt from the compiled shaders.
* **Textures**, with their original compression, sRGB and LOD-group settings.
* **Skeletal meshes**: skeleton, skin weights, morph targets, sockets, the game's own normals and tangents, and material slots.
* **Static meshes**.
* **Shaders**: decompiled to HLSL, including the engine's global shader cache. This is only in the extraction modes.

---

## Contents

1. [Requirements](#requirements)
2. [Quick start](#quick-start)
3. [Settings in LiSUncook.bat](#settings-in-lisuncookbat)
4. [Ways to run it](#ways-to-run-it)
5. [Modes](#modes)
6. [What you get](#what-you-get)
7. [Running it again](#running-it-again)
8. [Manual steps in UE 4.23](#manual-steps-in-ue-423)
9. [Command-line reference](#command-line-reference)
10. [Troubleshooting](#troubleshooting)
11. [How it works](#how-it-works)
12. [Limits](#limits)

---

## Requirements

| What | Why |
|---|---|
| **Windows** | for `LiSUncook.bat`; the Python tool itself also runs elsewhere |
| **Python 3.8 or newer** from [python.org](https://www.python.org/downloads/), with **"Add Python to PATH"** ticked during setup | runs the tool |
| **numpy** and **Pillow** | mesh export, texture decoding and graph restoration |
| **Unreal Engine 4.23** (Epic Games Launcher) | builds the uncooked `.uassets`; not needed for `MODE=files` |
| The game's files **extracted from its `.pak` files** | the tool reads loose `.uasset` files, not `.pak`. LiS Remastered keeps everything (including texture mips and mesh buffers) inside each `.uasset`; split `.uexp`/`.ubulk` files from other UE4 games work too |

Install the two Python packages once, in Command Prompt:

```
py -3 -m pip install numpy pillow
```

Optional but recommended: put the game's **`AssetRegistry.bin`** next to the `Content` folder. It gives materials their real default textures and each texture the right sampler type.

---

## Quick start

1. Unzip LiS Uncook to a folder, e.g. `D:\LiSUncook`.
2. **Drag the game's `Content` folder** (e.g. `D:\LiSR\Content`) **onto `LiSUncook.bat`.**
3. Wait for `Done`, then press any key to close the window.
4. Open `D:\LiSR\Content_UncookedUAssets\LiSRebuild.uproject` in **Unreal Engine 4.23**. The uncooked assets are in the Content Browser, at their original game paths.

The first line in the console tells you what is running, e.g.:

```
LiS Uncook 1.9.3 - mode: uassets -> D:\LiSR\Content_UncookedUAssets
```

If Unreal Engine 4.23 isn't found, the tool stops before doing any work. Set `UE_ENGINE`, explained next.

---

## Settings in LiSUncook.bat

Right-click `LiSUncook.bat` → **Edit**. The settings are at the top:

```bat
set "MODE=uassets"
set "UE_ENGINE="
set "UE_PROJECT="
set "OUTPUT="
set "EXTRA="
```

| Setting | Meaning | Default (empty) |
|---|---|---|
| `MODE` | `uassets` = only uncooked `.uassets`<br>`extract` = extracted files **and** `.uassets`<br>`files` = only extracted files, no Unreal | `uassets` |
| `UE_ENGINE` | Your UE 4.23 folder, e.g. `C:\Program Files\Epic Games\UE_4.23` | auto-detected |
| `UE_PROJECT` | Build into an existing project (a `.uproject` or its folder) | the output folder becomes the project |
| `OUTPUT` | Output folder | `<Content>_UncookedUAssets` (uassets), `<Content>_Uncooked` (extract/files) |
| `EXTRA` | More options, e.g. `--full`, `--ue-workers 2`, `--keep-work` | none |

The window uses the same settings when you double-click the `.bat`.

---

## Ways to run it

| How | What happens |
|---|---|
| **Drag the `Content` folder** onto `LiSUncook.bat` | Everything is processed with your settings. No window opens. |
| **Drag `.uasset` / `.umap` files** onto it | Only those files are processed, into `Uncooked\` next to the tool. |
| **Drag the output of a `MODE=files` run** onto it | Only the rebuild into `.uassets` runs. |
| **Double-click** it | The window opens, pre-filled with your settings (see below). |
| **Command Prompt** | `LiSUncook.bat "D:\LiSR\Content"`, with options as in the [reference](#command-line-reference). |

**The window:**

1. **Content folder → Browse…** and pick the game's `Content` folder. The output folder fills in by itself.
2. **Global shader cache** and **Asset registry** are found automatically when they sit next to the game files.
3. Under **Rebuild into uncooked .uassets**, choose a mode:
   1. Uncooked .uassets only (default)
   2. Extracted files + uncooked .uassets
   3. Extracted files only (no Unreal)
4. Set **Engine** if UE 4.23 wasn't detected, and optionally **Project**.
5. Press the main button. **Cancel** stops after the current files, and **Open output** opens the folder.

The **Extracted files** options only apply to modes 2 and 3; **Textures** and **Meshes** apply to all modes.

`RebuildUAssets.bat` still works too: drag an extraction output folder onto it to rebuild that folder.

---

## Modes

### `uassets` (default) — only uncooked .uassets

Nothing is extracted: no `.dds`, `.png`, `.json`, `.fbx`, `.glb` or `.html` files, and no `.asm`, `.dxbc` or `.hlsl` shaders. The output folder becomes a UE 4.23 project:

```
Content_UncookedUAssets\
  LiSRebuild.uproject
  Config\
  Content\                 <- the uncooked .uassets, at their original /Game paths
  _LiSUncook_logs\         <- Unreal's log, rebuild report, any error files
  _LiSUncook_manual\       <- only if a manual step needs a file (e.g. an extra LOD .fbx)
  _lisuncook_state.json    <- remembers what is done, for fast re-runs
```

How it works:
* **Temporary files:** Unreal needs a few files to import from (meshes as `.fbx`, textures as `.png`). The tool writes them to a hidden temporary folder, `.lisuncook_work`, and deletes it at the end of every run, even if some assets fail.
* **Same assets as `extract`:** the rebuild scripts are identical to the ones `extract` mode writes, so the `.uassets` are the same.
* **Old files are kept:** files from an earlier extraction are never mixed in, and never deleted. If the output folder still holds some, the tool tells you, and you can delete them yourself.

### `extract` — extracted files and uncooked .uassets

You get everything in [What you get](#what-you-get) in `<Content>_Uncooked`. The uncooked `.uassets` go into `<Content>_Uncooked\_RebuildProject\Content`.

### `files` — only extracted files

Same files as `extract`, without starting Unreal; UE 4.23 isn't needed. You can rebuild later by dragging that output folder onto `LiSUncook.bat`.

---

## What you get

### Uncooked .uassets (modes `uassets` and `extract`)

Unreal itself imports and saves every asset, so they are normal editor assets:

| Asset | How it's rebuilt |
|---|---|
| Textures | Imported from the decoded image, then the cooked settings are applied: compression, sRGB, LOD group, filter, address modes… |
| Materials | Node graph restored from the compiled shaders, with named parameters and their defaults |
| Material instances | Parent, scalar/vector/texture overrides. Parents are built before children |
| `<Instance>_RestoredGraph` | A standalone material with the instance's own compiled permutation (turn off with `--no-restored-instances`) |
| Skeletal meshes | Skeleton, skin weights, all morph targets, the game's normals and tangents, and materials assigned to their slots. Sockets are added when the editor allows it |
| Skeletons | Created with the first mesh that uses them, at their original path, so meshes share one Skeleton asset as in the game |
| Static meshes | Geometry, all UV channels, vertex colours, materials, lightmap settings |
| Foliage types | Recreated with all their settings: mesh, override materials, density, scaling, Z offset, cull distance, lighting… The mesh is linked when it is in the project; otherwise it's listed as a manual step |

### Extracted files (modes `extract` and `files`)

Written next to each asset, mirroring the game's folders:

| File | Contents |
|---|---|
| `<Asset>.json` | Full package dump: imports, exports and every property |
| `<Material>.material.txt` / `.material.json` | Settings, parameters and defaults, Material buffer layout, texture slots, compiled shader list, restored-graph check |
| `<Material>.graph.html` | Interactive view of the restored node graph (pan/zoom in a browser) |
| `<Material>_Shaders\…\*.hlsl` | Decompiled HLSL of every shader, with parameter names commented |
| `….asm` / `….dxbc` | Disassembly / raw shader blob (for RenderDoc, 3DMigoto…) |
| `_GlobalShaders\GlobalShaderCache-PCD3D_SM5\…` | The same for the engine's global shader cache, with `_index.txt` |
| `<Texture>.dds` | Every mip exactly as cooked, no recompression; cube maps included |
| `<Texture>.png` / `.hdr` | Importable image. BC5 normal maps get their blue (Z) channel rebuilt |
| `<NormalMap>_GL.png` | Normal map with green flipped (OpenGL style) for Blender, Maya and glTF |
| `<Texture>.texture.json` | Size, format, mips and cooked settings |
| `<Mesh>.fbx`, `<Mesh>_LOD1.fbx`… | FBX 7.4: skeleton, skin weights, morph targets, the game's normals/tangents, UVs, colours, material slots |
| `<Mesh>.glb` | Quick-look glTF with the game's normal and base-colour textures linked |
| `<Mesh>.mesh.json`, `<Skeleton>.skeleton.json` | Bones, sockets, slots and their textures, LOD and section layout |
| `*_rebuild.py` | The UE 4.23 Python scripts the rebuild runs (you can also run them by hand: **File → Execute Python Script…**) |
| `_asset_index.csv` | Every asset in the game, from `AssetRegistry.bin` (opens in Excel) |
| `_uncook_report.json` | Per-file status |

---

## Running it again

Run it the same way. Only what changed is redone:
* packages whose files changed since the last run;
* assets that failed last time;
* `.uassets` you deleted from the project.

An unchanged re-run takes a few seconds. To redo everything, add `--full` to `EXTRA`, or tick **Redo everything** in the window.

For big jobs (300+ assets to rebuild), several Unreal processes run side by side: up to 6, depending on your cores and RAM. Set `--ue-workers N` to choose the number yourself.

**Batches and interruptions.** Unreal is started for batches of up to 800 assets at a time, which keeps its memory use down on the full game (about 20,000 assets). The console shows a progress line for each asset, with an estimate of the time left in the batch:

```
LiSUncook: batch 3/26: [412/800] texture /Game/Char/Max/T_Max01_Head_N, about 9 min left in this batch
```

Every asset is saved as soon as it's built. If Unreal crashes, or you close the window, just run the tool again:
* the packages already uncooked are reused from the hidden `.lisuncook_work` folder;
* the assets already saved are skipped;
* it continues where it stopped.

The hidden folder is removed once everything is rebuilt.

---

## Manual steps in UE 4.23

UE 4.23's Python can't do everything, so the console lists any remaining steps under **Manual steps left**. They are also in `_LiSUncook_logs\_rebuild_report.json`:

| Step | Where to do it |
|---|---|
| **Extra mesh LODs** (`_LOD1.fbx`…, kept in `_LiSUncook_manual`) | Skeletal/Static Mesh Editor → LOD Settings → **LOD Import** |
| **Custom Data 0/1** and **Pixel Depth Offset** pins (e.g. MM_Hair, MM_Eye) | In the material editor, drag the node commented `CONNECT THIS TO THE MATERIAL PIN: …` onto that pin |
| **Static switch values** of material instances | Tick them in the instance editor as listed |
| **Sockets**, if the editor couldn't add them | Skeleton/Mesh editor, with the listed bone, location and rotation |

The rebuild runs Unreal without a renderer, so material shaders compile the first time you open the project. Expect a few minutes; they're cached after that.

---

## Command-line reference

```
LiSUncook.bat "D:\LiSR\Content"                         uncooked .uassets (default mode)
LiSUncook.bat "D:\LiSR\Content" --mode extract          files + .uassets
LiSUncook.bat "D:\LiSR\Content" --mode files            files only
LiSUncook.bat rebuild "D:\LiSR\Content_Uncooked"        rebuild an extraction output
```

Without the `.bat`: `py -3 run_lisuncook.py …` or `python -m lisuncook …`, with the same arguments.

| Option | Meaning |
|---|---|
| `-o PATH` | Output folder |
| `-m`, `--mode uassets\|extract\|files` | What to produce (default `uassets`) |
| `--engine PATH` | UE 4.23 folder or `UE4Editor-Cmd.exe` |
| `--project PATH` | Build into an existing project |
| `-r PATH` | `AssetRegistry.bin` (found automatically next to `Content`) |
| `-g PATH` | Global shader cache (found automatically) |
| `-f FILE` | Process single files (repeatable) |
| `-j N` | Worker processes for uncooking (default: all cores but one) |
| `--ue-workers N` | Unreal processes side by side (default: automatic) |
| `--full` | Redo everything |
| `--keep-work` | Keep the temporary work folder (uassets mode, for debugging) |
| `--no-textures`, `--no-meshes` | Leave out textures / meshes |
| `--no-restored-instances` | Don't create `<Instance>_RestoredGraph` materials |
| `--keep-missing-parents` | Leave instances unparented when their parent isn't available |
| `--editor-gui` | Run the rebuild in the visible editor instead of headless (`extract` mode and `rebuild`) |
| `--dry-run` | Show the rebuild plan and Unreal command only (`extract` mode and `rebuild`) |
| `--no-rebuild` | Same as `--mode files` |
| `--no-shaders`, `--no-hlsl`, `--no-asm`, `--no-raw`, `--no-json`, `--no-glb`, `--no-scripts` | Leave out parts of the extraction (extract/files modes) |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Messages like `LogWindows: Failed to load 'aqProf.dll' (GetLastError=126)` | Harmless: Unreal prints these at every start (optional profiler DLLs). Version 1.9.1 hides them |
| Nothing seems to happen after `Starting Unreal` | Loading the editor takes a minute or two; then a progress line appears for every asset |
| `Unreal stopped before finishing` | Run the tool again; it continues where it stopped |
| `Unreal Engine 4.23 was not found` | Set `UE_ENGINE` in `LiSUncook.bat`, or the **Engine** field in the window |
| `No module named numpy` / `PIL` | `py -3 -m pip install numpy pillow` |
| `'py' is not recognized` | Reinstall Python with **Add Python to PATH** ticked |
| The console doesn't show `LiS Uncook 1.9.0` | An older copy is running; check which folder the `.bat` is in |
| Old `.dds`/`.png`/`.json` files in `Content_Uncooked` | Those are from an earlier version or an extraction mode. Version 1.9's default mode writes to `Content_UncookedUAssets`. Delete the old folder if you don't need it |
| Some assets `FAILED` | See `_LiSUncook_logs\_rebuild_unreal.log` and `_rebuild_report.json`. They are retried on the next run |
| A texture or static mesh fails | Send the `.error.txt` from `_LiSUncook_logs\errors` together with the asset's `.uasset` |
| Textures look low-res | The `.texture.json` (extract mode) notes which mips were found; please send that texture's `.uasset` |

---

## How it works

**Restored material graphs.** Cooking deletes the material editor graph, so the tool rebuilds an equivalent one from the compiled shaders:
1. **Lift:** the base-pass pixel shader is turned into a dataflow graph, and a built-in bytecode interpreter checks the result bit for bit.
2. **Find the outputs:** each material output (Base Color, Normal, Roughness, Opacity Mask, AO, Pixel Depth Offset…) is located by matching graph values against how the engine encodes it.
3. **Emit nodes:** parameters, texture samples, engine values (WorldPosition, CameraVector, Time…) and common patterns (Lerp, Power, Normalize…) become real nodes. Anything without a node equivalent becomes a small Custom node.
4. **Verify:** the node graph is evaluated numerically and compared with the shader on random inputs.

The result is functionally equivalent, but not the artist's original layout: material functions are inlined, and static switches are baked into the permutation that was compiled.

**Meshes.** Vertex buffers, skin weights and morph targets are decoded from the cooked render data. They are written to FBX in Unreal's own axis convention, so they re-import with no rotation or scale fixes. Normals and tangents are the game's own, written bit for bit, and the import is told to keep them.

**Textures.** The cooked mips are read from the `.uasset` (or a `.ubulk` next to it, in games that use one). BC1–BC7 are decoded with Pillow, then imported into Unreal with the original settings.

**Shaders** (extraction modes). The DXBC bytecode is translated into HLSL bit-exactly. Resource names are rebuilt from UE's tables, because the game strips the shaders' reflection data.

---

## Limits

* Works on **extracted** files; it doesn't open `.pak` files.
* **Not rebuilt:** animations, sounds, maps/levels, blueprints, physics assets, static-mesh collision, material functions. In extraction modes they still get a full property dump.
* Restored material graphs don't yet include vertex-shader logic (World Position Offset, custom UVs), Refraction or tessellation.
* **Checked against game files:** the skeletal-mesh reader, on `CH_S_Max01` (2 LODs, 50 morph targets, 6 sockets).
* **Static meshes from LiS Remastered aren't decoded yet** (the format differs from stock UE 4.22/4.23), so foliage types can't link their mesh yet. Send one `SM_….uasset` to get this fixed.
* **Not yet checked against game files:** the texture reader. If one fails, please send the error file mentioned in [Troubleshooting](#troubleshooting).
* 5 global shaders are Shader Model 6 (DXIL); they are saved as `.dxil` and not decompiled.
