# Textured FLAME head from a phone capture — design

Date: 2026-12-03. Status: draft, waiting for approval.

## Intent

The project has diverged: for now the goal is a **visually realistic head of the
person**, built from their own iPhone capture. Physics comes later — muscles,
skull and the Ziva rig are out of scope until the look is right.

FLAME (the open statistical head model) is the core, because:

- it gives a clean, complete, watertight-enough surface from noisy phone depth
  (about 1.1 mm roughness that no fit setting removed in the lab-head pipeline);
- it has a fixed UV layout, so photos can be baked into one texture;
- it is a real mesh, which the later muscle step can register the lab head to;
- it is the base for the realism upgrade (FLAME-rigged Gaussian splats from
  video), so this work is step one of that, not a detour.

Apple Personas were considered and rejected: no mesh or splat export, Vision
Pro only, and not reproducible in a paper.

## Goals

1. From an existing guided/burst capture (front, left, right: RGB, depth,
   478 MediaPipe landmarks), produce a **textured FLAME head**: mesh + UV texture
   that opens in Blender and Maya.
2. **Recognisable**: a side-by-side of the render against each of the three
   photos, same camera, should read as the same person.
3. **Measured**: every run writes the numbers that say how good the fit is
   (below), like the existing `runs/*/metrics.json`.
4. Runs on a Mac in plain Python (numpy, scipy, trimesh, Pillow). No torch, no
   NVIDIA GPU, no Maya.
5. Works on the captures already in `captures/` — no new capture needed.

## Non-goals (for this step)

- Hair beyond FLAME's scalp shell; eyelashes; teeth or mouth interior.
- Relighting: the photos' lighting stays baked into the texture.
- Animation, speech, the keyboard UI, Gaussian splats.
- Muscles, skull, Ziva, or any change to the lab-head pipeline.
- Viewing on Vision Pro.

## Anti-goals (a failure even if it runs)

- Changing the existing lab-head fit (`pipeline/fit_subject.py` and what it
  calls) or its outputs. The FLAME path is a new, separate entry point.
- A face that matches the depth numbers but looks wrong: overfitting noise into
  lumps (the lab pipeline already showed this), visible seams between the three
  photos, or background/hoodie colour baked onto the face.
- Committing FLAME model files (licence forbids redistribution) or any subject
  name; subjects stay anonymous codes.
- Judging expression from MediaPipe blendshapes (CLAUDE.md: they are wrong on
  these subjects).

## Constraints

- **FLAME files are licensed.** The user registers at flame.is.tue.mpg.de,
  accepts the licence and downloads them; they live outside git (path in an
  env var or a git-ignored folder). Needed:
  - FLAME 2023 model (`flame2023.pkl` or equivalent: template, shape and
    expression bases, joint regressor, LBS weights);
  - FLAME texture space / UV layout (mesh with UVs; the albedo model is optional,
    for filling unseen areas);
  - a MediaPipe→FLAME landmark embedding (MICA publishes
    `mediapipe_landmark_embedding.npz`, 105 landmarks, barycentric). If it can't
    be used, fall back to a hand-made map like `config/landmark_to_vertex.json`.
- The FLAME pickle holds chumpy objects. Read it without chumpy or torch, the
  same way `load_flame_embedding` already stubs `torch.*` (see
  `docs/METRIC_EVALUATION.md`).
- Units are mm in the capture's camera frame, as the existing pipeline uses.
  FLAME is in metres — convert once, at load.
- Capture facts that still apply (CLAUDE.md): mirror check verdicts
  (`capture.json` `labels: swapped` on the 30 Oct capture), keep only depth
  inside the face oval, smooth the scan (`denoise_cloud`), drop unreliable
  silhouette/chin landmarks, turned views give depth only after `bend_onto`.
  Reuse those functions; don't re-derive them.
- The local Python (3.15) has no numpy; the builder sets up a venv per
  `pyproject.toml` and adds Pillow.

## Approaches considered

| | What | Trade-off | Picked? |
|---|---|---|---|
| **A** | Fit FLAME to landmarks + depth from the existing captures; bake the three photos into FLAME's UV texture | Mac only, no new capture, clean mesh for the muscle step later. Looks like a good textured scan, not a Persona: hair is a shell, lighting baked in | **Yes — chosen by the user, 2026-12-03** |
| B | A, then train FLAME-rigged Gaussian splats (GaussianAvatars / GAF style) from a new video capture | Most realistic. Needs an NVIDIA GPU, an app change for video, hours of training per person | Later upgrade; A is its first step |
| C | Plain Gaussian splat / photogrammetry scan, no FLAME | Realistic but unrigged and not a surface; can't feed the muscle step | Dropped |

## Design

New code goes in a new package, `flame/`, with one entry point
`flame/fit_head.py <capture id>`. It reuses `pipeline/capture.py`,
`pipeline/nonrigid.py` (`denoise_cloud`, `cloud_normals`),
`pipeline/merge_views.py` and `core/io.py` (`RunDir`, `save_obj`,
`write_json_atomic`), importing them and never editing them.

**1. Load.** Capture via `load_capture` (mirror relabelling included). FLAME
model, UVs and landmark embedding from the licensed folder.

**2. Scan.** Merge the three views' depth into one cloud as the lab pipeline
does (face-oval mask, denoise, turned views bent onto the front).

**3. Fit FLAME** — scipy least squares, coarse to fine:
- similarity (scale, rotation, translation) from embedded landmarks;
- + shape (first ~100 of 300 components, then more) and jaw/neck pose;
- + expression (~50 components) so the near-neutral face isn't forced to
  exact neutral;
- terms: landmark distance (only `View.valid` landmarks), scan point-to-surface
  distance (trimmed), shape/expression priors (Gaussian, FLAME's own scale).

**4. Detail (optional, flag `--detail`).** FLAME has only 5,023 vertices, so
first subdivide once (loop subdivision; UVs interpolated). Then move seen
vertices along their normals the way `pipeline/detail.py` already does for the
lab skin (0.8× the smoothed distance to the denoised scan, clamp 4 mm, faded
near the eye/mouth openings and unseen skin) — reuse its logic rather than
writing a new one. Stop at the depth's noise level (~0.85–1.1 mm); the lab
pipeline showed fitting below that makes lumps. The un-subdivided FLAME mesh and
its parameters are kept too, because later steps need FLAME topology.

**5. Texture.** For each texel of FLAME's UV map: find its 3D point, and for each
of the three views test visibility (depth test against the rendered fit) and
project into that view's RGB using the capture intrinsics. Note `View.K` is
scaled to the depth size; RGB needs its own scale (`rgb width /
intrinsics_ref_width`), and if `*_rgb_upright.jpg` is used, the same rotation
(and the mirror fix in `CameraManager.uprightBuffer`) must be applied to the
projected pixels. Check by drawing the projected landmarks on each photo before
baking anything. Blend views
weighted by how square-on the surface faces the camera, with feathered weights
at view edges so no seam shows. Texels no view saw (back of head, under chin,
inside ears) get a fill — FLAME albedo mean tinted to the person's skin colour,
or a diffusion fill from seen neighbours; builder's choice. Eyes and the mouth
interior are masked out of the photo projection.

**6. Output** under `runs/<capture id>_flame/`:
- `head.obj` + `head.mtl` + `head_texture.png` (opens in Blender/Maya);
- `fit.npz`: FLAME parameters (shape, expression, pose, scale) and the
  frame transform, so later steps can rebuild the mesh;
- `metrics.json` (committed, like other runs); everything else git-ignored;
- `compare_<view>.png`: render of the textured head from each capture camera next
  to that photo, and a turntable strip.

## Measures (metrics.json)

- Scan → surface distance, median and p90, mm (target: median ≈ depth noise,
  ~1 mm; well below it means overfitting).
- Landmark error per region (eyes, nose, lips, jaw), mm.
- Folded/flipped triangles after `--detail`.
- Texture coverage: % of face-region texels seen by at least one view.
- Seam score: colour difference across view boundaries.

The final judge is the side-by-side pictures, looked at by a person.

## Tests

pytest, in `tests/test_flame_*.py`, using a synthetic FLAME head (known
parameters) rendered into a fake capture: the fit recovers the parameters, the
texture bake reproduces a known texture, and the loader works without chumpy or
torch. Tests skip when the licensed FLAME files are absent.

## Later (not this step)

- B: video capture in the app and FLAME-rigged Gaussian splats on a GPU machine.
- Muscles: register the lab head (or its skin) to the fitted FLAME surface, then
  carry the existing bone/muscle placement over.

## Left to the builder

- Exact component counts, weights and stopping rules for the fit.
- Fill method for unseen texels; texture resolution (start 2048²).
- Renderer for the comparison pictures (a small numpy rasteriser, or trimesh +
  pyrender if it installs cleanly on the Mac).
- Where the FLAME folder path is configured (env var `FLAME_DIR` suggested).

## Calls made without asking (check these)

- New `flame/` package and `runs/<id>_flame/` output, separate from the lab-head
  pipeline.
- First milestone uses the 10 Nov burst capture (`s01_20261110T212937Z_burst`,
  mirror check OK); the 30 Oct guided capture second.
- Texture starts at 2048², and the face is subdivided once for detail.
- Comparison pictures and metrics, not a viewer app, are the deliverable for
  "does it look like them".
