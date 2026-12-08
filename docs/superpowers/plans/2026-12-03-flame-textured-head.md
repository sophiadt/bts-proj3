# Textured FLAME Head Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python flame/fit_head.py <capture id>` turns an existing front/left/right capture into a textured FLAME head (OBJ + MTL + PNG), FLAME parameters, metrics and photo comparisons.

**Architecture:** A new `flame/` package, separate from the lab-head pipeline. It reuses `pipeline.merge_views.merge` for the merged, cleaned scan in the lab "fit frame" (mm, Y-up, face toward −Z), fits FLAME there with scipy least squares, optionally subdivides and runs `pipeline.detail.detail_pass`, then bakes the three raw RGB photos into FLAME's UV map using per-view camera poses found from landmarks.

**Tech Stack:** Python ≥3.11 in a local `.venv`; numpy, scipy, trimesh, rtree, networkx, matplotlib, Pillow, pytest. No torch, no chumpy, no GPU, no Maya.

**Spec:** `docs/superpowers/specs/2026-12-03-flame-textured-head-design.md`

## Global Constraints

- **Local only. Never `git push`, never open a PR.** Commits go on local branch `flame-head` cut from `Nov-14`.
- Never edit existing files under `pipeline/`, `core/`, `rig/`, `tools/`, `config/`; only import from them. Exceptions: `.gitignore` and `pyproject.toml` (Task 1).
- FLAME files are never committed. They live in `$FLAME_DIR`, default `flame_data/` (git-ignored).
- All lengths in mm. FLAME is in metres: multiply by 1000 once, at load.
- Subjects are anonymous codes (`s01`); no names anywhere.
- Never use MediaPipe blendshapes for anything.
- Commit messages: one short line, no co-author line (CLAUDE.md).
- Run outputs: `runs/<subject>/flame/<timestamp>_<id>/` via `core.io.RunDir(subject, "flame", "flame/fit_head.py")`; only `metrics.json` is tracked (existing `.gitignore` rule).
- First target capture: `s01_20261110T212937Z_burst` (mirror verdict OK).

## Review Focus

1. **Capture with `labels: swapped` in `capture.json`** (the 30 Oct guided capture): the head must not come out mirrored. Task 7 refuses any capture whose mirror verdict is not OK, with the verdict in the message (test in Task 7).
2. **Landmarks with no depth (`null`) or flagged unreliable:** must be ignored by the fit and by camera-pose estimation, not treated as 0 (tests in Tasks 4 and 6).
3. **A view missing** (only `front` present, or a `single` capture): the bake must still work from what exists; unseen texels get filled (test in Task 6).
4. **Back of head / under chin never seen:** filled, not black, and not tinted by hair or hoodie (fill test in Task 6; the face-oval scan mask already keeps the hoodie out of the fit).
5. **`$FLAME_DIR` missing or incomplete:** the CLI stops with a message naming the missing file and the download site, before any work (test in Task 7).

---

### Task 1: Branch, venv, FLAME model loader

**Files:**
- Modify: `.gitignore` (add `flame_data/`), `pyproject.toml` (add `Pillow` to dependencies)
- Create: `flame/__init__.py`, `flame/model.py`
- Test: `tests/test_flame_model.py`

**Interfaces:**
- Produces:
  - `flame.model.FLAME_DIR: Path` (env `FLAME_DIR`, default `<repo>/flame_data`)
  - `class FlameModel` with fields `v_template (N,3) mm`, `shapedirs (N,3,S) mm`, `exprdirs (N,3,E) mm`, `posedirs (N*3, 36) mm`, `J_regressor (5,N)`, `weights (N,5)`, `parents (5,) int`, `faces (F,3) int`; constructor `FlameModel(**arrays)`.
  - `FlameModel.vertices(shape=None, expr=None, pose=None) -> (N,3)`; `pose` is `(5,3)` axis-angle for joints [global, neck, jaw, eye_l, eye_r]; missing args mean zeros; shorter `shape`/`expr` vectors use the leading components.
  - `load_flame(path: Path) -> FlameModel` — reads the FLAME 2023 pickle with an `Unpickler.find_class` that maps `chumpy.*` to a stub whose `__setstate__` keeps the array (`x` / `r` attribute) and `scipy.sparse` through, so no chumpy or torch import happens. `shapedirs` in the pickle holds shape (first 300) then expression (next 100) components; split them.
  - `find_flame_files(flame_dir=FLAME_DIR) -> dict(model=Path, uv_mesh=Path, mp_embedding=Path)`; raises `FileNotFoundError` naming each missing file and `https://flame.is.tue.mpg.de`.
  - `tests/flame_toy.py::toy_model() -> FlameModel` — an icosphere (subdivisions=3, radius 90 mm) with 10 random-but-seeded shape and 5 expression directions (±5 mm scale), 5 joints whose weights split the sphere into head / lower-third "jaw" etc. Used by every later task's tests.

- [ ] **Step 1:** `git switch Nov-14 && git switch -c flame-head`; `python3 -m venv .venv && .venv/bin/pip install -e '.[test]'` after adding Pillow. Expected: `.venv/bin/python -c "import numpy, scipy, trimesh, PIL"` prints nothing.
- [ ] **Step 2: Write failing tests** in `tests/test_flame_model.py`:
  - `test_zero_params_is_template`: `m = toy_model(); assert np.allclose(m.vertices(), m.v_template)`
  - `test_shape_is_linear`: `m.vertices(shape=[1.0]) - m.v_template == m.shapedirs[:, :, 0]` (allclose)
  - `test_jaw_rotation_moves_only_jaw`: rotate jaw 0.3 rad about x; vertices with jaw weight 0 move < 1e-9 mm, jaw-weighted ones move > 1 mm
  - `test_loader_stubs_chumpy(tmp_path)`: pickle a dict whose `shapedirs` is an instance of a class registered as `chumpy.ch.Ch` in a fake `sys.modules['chumpy.ch']`, remove the fake module, then `load_flame` reads it and `'chumpy' not in sys.modules` after
  - `test_missing_files_message(tmp_path)`: `find_flame_files(tmp_path)` raises `FileNotFoundError` whose message contains `flame.is.tue.mpg.de`
  - `test_real_flame_loads` (skip unless files exist): 5023 vertices, 9976 faces, `vertices()` bbox height 180–280 mm
- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_flame_model.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4:** Implement `flame/model.py`. `vertices()` = standard FLAME LBS: `v = template + shapedirs·β + exprdirs·ψ`; `J = J_regressor @ v`; pose blendshapes `posedirs @ (R[1:]−I).ravel()` (joints 1–4); global transforms down the `parents` chain; skin with `weights`.
- [ ] **Step 5:** Run tests. Expected: PASS (real-file test SKIPPED without files).
- [ ] **Step 6:** Commit: `git add .gitignore pyproject.toml flame tests/test_flame_model.py tests/flame_toy.py && git commit -m "FLAME model loader without chumpy or torch"`

### Task 2: UV mesh and MediaPipe landmark embedding

**Files:**
- Create: `flame/assets.py`
- Test: `tests/test_flame_assets.py`

**Interfaces:**
- Consumes: `find_flame_files`, `FlameModel.faces`
- Produces:
  - `load_uv(path) -> (uv (T,2) float in [0,1], uv_faces (F,2→3) int)` — from FLAME's textured template OBJ (`vt` and the `f a/b` indices); faces must equal the model's `faces` in order (asserted).
  - `class Embedding(faces_idx (L,), bary (L,3), mp_index (L,))`; `load_mp_embedding(path) -> Embedding` (MICA `mediapipe_landmark_embedding.npz`: keys `lmk_face_idx`, `lmk_b_coords`, `landmark_indices`).
  - `embed(V, faces, emb) -> (L,3)` barycentric points.
- [ ] **Step 1: Failing tests:** `test_embed_vertex_corner` (bary `[1,0,0]` returns that face's first vertex exactly); `test_embed_centroid`; `test_uv_obj_roundtrip(tmp_path)` (write a 2-triangle OBJ with `vt`, read back identical uv and uv_faces); `test_real_embedding` (skip without files: `mp_index` in 0..477, length 105).
- [ ] **Step 2:** Run, expect FAIL. **Step 3:** Implement. **Step 4:** Run, expect PASS.
- [ ] **Step 5:** Commit `"FLAME UV and MediaPipe embedding readers"`.

### Task 3: Scan in the fit frame

**Files:**
- Create: `flame/scan.py`
- Test: `tests/test_flame_scan.py`

**Interfaces:**
- Consumes: `pipeline.capture.resolve_capture, load_capture`, `pipeline.merge_views.merge`, `pipeline.fixture.load_fixture`, `pipeline.fit_subject.load_template_bodies`, `pipeline.fixture.SKIN`, `pipeline.nonrigid.denoise_cloud`
- Produces: `load_scan(capture: str) -> Scan` where `Scan` is a dataclass: `capture_id: str`, `views: dict[str, View]`, `landmarks (478,3) fit frame mm`, `valid (478,) bool`, `cloud (M,3)`, `cloud_normals (M,3)`, `per_view: dict` (from `merge`). The cloud is `denoise_cloud(mv["cloud"], k=32)` as CLAUDE.md prescribes.
- [ ] **Step 1: Failing test** `test_burst_scan` (skip if the capture folder is absent): `load_scan("s01_20261110T212937Z_burst")` → `valid.sum() > 400`, `len(cloud) > 10000`, nose tip landmark (`pipeline.canonical.NOSE_TIP`) has the smallest z among valid landmarks (face toward −Z).
- [ ] **Step 2:** Run, FAIL. **Step 3:** Implement — the template skin passed to `merge` is `bodies[fx.SKIN]["out"]` exactly as `pipeline/fit_subject.py:382-391` does. **Step 4:** Run, PASS.
- [ ] **Step 5:** Commit `"Merged capture scan for the FLAME fit"`.

### Task 4: FLAME fit

**Files:**
- Create: `flame/fit.py`
- Test: `tests/test_flame_fit.py`

**Interfaces:**
- Consumes: `FlameModel`, `Embedding`, `embed`, `Scan` fields
- Produces:
  - `@dataclass FlameFit: scale: float, R (3,3), t (3,), shape (S,), expr (E,), pose (5,3), verts (N,3) fit frame mm, info: dict`
  - `fit_flame(model, emb, landmarks, valid, cloud, n_shape=100, n_expr=50) -> FlameFit`
  - `FlameFit.to_npz(path)` / `FlameFit.from_npz(path)`
- Algorithm (the choices tests don't pin):
  1. Initial similarity: Kabsch-with-scale from `embed(model.vertices())` to `landmarks[emb.mp_index]`, valid ones only. FLAME faces +Z and the fit frame faces −Z; Kabsch handles it, but start rotation search from a 180° yaw if the first solve's residual > 10 mm.
  2. `scipy.optimize.least_squares` (`loss="soft_l1"`, `f_scale=2.0` mm), three stages: (a) similarity only, landmarks only; (b) + shape[:n_shape], jaw and neck pose; (c) + expr[:n_expr] and scan term.
  3. Residuals: landmark distances (valid only) weight 1; scan term = distance from each of ≤20k random cloud points to the closest point on the current mesh (trimesh `closest_point`, recomputed per outer iteration, 5 outer iterations; drop points > 10 mm, i.e. trimmed); priors `shape/σ=1` weight 0.03·sqrt(#res), `expr` weight 0.05·sqrt(#res), pose weight 0.1.
  4. `info` holds per-stage landmark median/p90 mm and scan median/p90 mm.
- [ ] **Step 1: Failing tests** (toy model, always run):
  - `test_recovers_similarity`: verts = similarity(scale 1.05, 20° yaw + 180°, t=(3,−5,400)) of `toy.vertices(shape=β)`; landmarks = embed of that on a toy embedding of 60 random faces; cloud = 5k surface samples + N(0, 1 mm) noise. Fit → vertex error median < 1.0 mm, scale within 1%.
  - `test_ignores_invalid_landmarks`: set 20 landmarks to `nan` and `valid=False`, plus 5 *valid=False* landmarks moved 50 mm; same tolerance holds.
  - `test_npz_roundtrip(tmp_path)`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5:** Commit `"FLAME fit to landmarks and scan"`.

### Task 5: Rasteriser and detail

**Files:**
- Create: `flame/raster.py`, `flame/detail.py`
- Test: `tests/test_flame_raster.py`, `tests/test_flame_detail.py`

**Interfaces:**
- Produces:
  - `raster.Camera(K (3,3), R (3,3), t (3,), width, height)`; `Camera.project(P) -> (uv px (n,2), z (n,))` (camera looks down +z, like the phone frame).
  - `raster.zbuffer(V, F, cam) -> (depth (H,W) float, face_id (H,W) int, -1 empty)` — numpy scanline/barycentric rasteriser over triangle bounding boxes.
  - `raster.render_textured(V, F, uv, uv_faces, tex (h,w,3), cam, light_dir=None) -> (H,W,3) uint8`.
  - `detail.subdivide(V, F, uv, uv_faces) -> (V2, F2, uv2, uv_faces2)` — `trimesh.remesh.subdivide` applied to both (V,F) and (uv,uv_faces); asserts same face count.
  - `detail.add_detail(V, F, scan, seen_mm=3.0) -> (V', info)` — `seen` = vertex within `seen_mm` of the cloud; `rim_dist` = Euclidean distance to the nearest boundary-loop vertex (mouth/neck rims); calls `pipeline.detail.detail_pass(V, F, scan.cloud, scan.cloud_normals, seen, rim_dist)`.
- [ ] **Step 1: Failing tests:** `test_zbuffer_nearest_wins` (two parallel quads at z=300 and z=400 → depth 300 in the overlap); `test_project_principal_point` (point on the optical axis lands at (cx,cy)); `test_subdivide_keeps_uv_match` (toy: face counts ×4 for both, each new face's uv centroid inside its parent's uv triangle); `test_detail_moves_toward_scan` (toy sphere, cloud = same sphere at radius +2 mm → median move 1–2 mm, no vertex moves > 4 mm).
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5:** Commit `"Numpy rasteriser and FLAME detail pass"`.

### Task 6: Camera poses and texture bake

**Files:**
- Create: `flame/texture.py`
- Test: `tests/test_flame_texture.py`

**Interfaces:**
- Consumes: `raster.Camera, zbuffer`, `embed`, `View` (`landmarks` camera frame mm, `valid`, `meta`)
- Produces:
  - `rgb_camera(view, V_fit, F, emb) -> Camera` — K at RGB resolution: `fx, fy, cx, cy` from meta scaled by `meta["rgb_width"] / meta["intrinsics_ref_width"]` (1.0 on current captures); image = raw `<view>_rgb.jpg` (sensor landscape, 4032×3024 — **not** the upright copy). R, t = rigid Kabsch from `embed(V_fit)` to `view.landmarks[emb.mp_index]`, valid ones only. Lens distortion ignored (stated in metrics).
  - `bake(V, F, uv, uv_faces, views: dict[str, tuple[Camera, ndarray image]], size=2048) -> (tex (size,size,3) uint8, report: dict)`. Per texel: 3D point via barycentric of its uv triangle; per view visible if its depth ≤ zbuffer depth + 2 mm; weight `cos(normal, to camera)^2`, zero below cos 0.2, multiplied by a feather that ramps 0→1 over the 40 px nearest the view's visible-region edge; weighted average. Eye and mouth-interior faces (FLAME masks if present, else faces inside the embedding's eye/inner-lip contours) get no photo colour. Unseen texels: iterative diffusion fill (repeated 3×3 mean over unseen texels only, ≥200 iterations or until filled) from seen ones.
  - `report = {coverage_face: float, seam_delta_e: float, n_views_used: dict}` (`seam_delta_e` = mean colour difference between the two highest-weight views where both weigh > 0.2).
  - `overlay_landmarks(view, cam, emb, V_fit) -> PIL.Image` — projected embedded landmarks (green) and MediaPipe's own (red) on the photo, for the visual check.
- [ ] **Step 1: Failing tests** (toy sphere, synthetic cameras at yaw −35°, 0°, +35°, 500 mm away, 800×600; synthetic texture = a known colour checker; each synthetic photo = `render_textured` of it):
  - `test_bake_recovers_texture`: baked vs known, mean abs error < 8/255 on texels seen by ≥1 view.
  - `test_single_view_still_bakes`: only the 0° view → `coverage_face > 0.3`, no texel is pure black.
  - `test_fill_has_no_black`: no texel with all channels < 5.
  - `test_camera_from_landmarks_ignores_invalid`: half the view's landmarks `nan`/invalid; recovered camera centre within 2 mm.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5:** Commit `"Texture bake from capture photos"`.

### Task 7: `fit_head.py` command

**Files:**
- Create: `flame/fit_head.py`
- Test: `tests/test_flame_cli.py`

**Interfaces:**
- Consumes: everything above; `pipeline.mirror_check` (the same verdict call `pipeline/fit_subject.py` makes before its gate at ~line 370); `core.io.RunDir, save_obj`.
- Produces: CLI `python flame/fit_head.py CAPTURE [--detail] [--tex-size 2048] [--n-shape 100] [--n-expr 50]`. Order: `find_flame_files` (fail fast) → mirror verdict must be `OK` else raise `RuntimeError` containing the verdict → `load_scan` → `fit_flame` → optional `subdivide` + `add_detail` → cameras → `bake` → write into `run.path/outputs/`: `head.obj` (with `vt`, `mtllib head.mtl`, `usemtl skin`), `head.mtl` (`map_Kd head_texture.png`), `head_texture.png`, `fit.npz`, `head_flame.obj` (un-subdivided FLAME topology); into `run.path/views/`: `compare_<view>.png` (render from that camera | photo, side by side), `landmarks_<view>.png`, `turntable.png` (8 yaws). `run.metrics`: `scan_to_surface_mm {median, p90}`, `landmark_mm {eyes, nose, lips, jaw, all}` (median), `folded_triangles`, `texture` (bake report), `fit_info`, `lens_distortion: "ignored"`.
- [ ] **Step 1: Failing tests:** `test_missing_flame_dir_fails_fast(tmp_path, monkeypatch)` (`FLAME_DIR=tmp_path` → non-zero exit, stderr names `flame.is.tue.mpg.de`, and no run folder created); `test_refuses_swapped_capture` (monkeypatch the mirror verdict to `LABELS_SWAPPED` → `RuntimeError` mentioning it); `test_end_to_end_real` (skip without FLAME files: on the burst capture, outputs exist, `head.obj` loads in trimesh with `process=False`, `scan_to_surface_mm.median` < 2.0).
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS (real test skipped if no FLAME).
- [ ] **Step 5:** Commit `"fit_head: textured FLAME head from a capture"`.

### Task 8: Local run and look

Needs the FLAME files in `flame_data/` (user downloads them).

- [ ] **Step 1:** `.venv/bin/pytest tests -q`. Expected: all FLAME tests pass, none skipped; existing tests unchanged (106 passed, 3 skipped before this work, plus the new ones).
- [ ] **Step 2:** `.venv/bin/python flame/fit_head.py s01_20261110T212937Z_burst` then again with `--detail`.
- [ ] **Step 3:** Open `landmarks_front.png` first: green and red dots must sit on the same features. If not, the camera or image orientation is wrong — fix before judging anything else.
- [ ] **Step 4:** Report to the user: the `compare_*.png` and `turntable.png` images, `metrics.json` numbers for both runs, and what looks wrong.
- [ ] **Step 5:** Commit the plan's code only, locally (`git status` must show no `flame_data/` and no heavy run files). **Do not push.**
