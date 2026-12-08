# FLAME hybrid: lab head fitted to a FLAME target — design

Date: 2026-12-03. Status: approved in conversation ("Yes, that hybrid").
Supersedes the full-FLAME head (2026-12-03-flame-textured-head-design.md) as the
deliverable; that work stays as the FLAME fit this builds on.

## Intent

The full textured FLAME head looked worse than the 22 Nov lab-skin fit: bald
dome, plastic fill, FLAME's coarse mesh. The user wants the **hybrid** first
recommended: the **lab head stays the model** (its skin, vertex order, holes and
rig), and **FLAME is only the fitting target**.

Why it should help: the lab skin today is pulled onto raw phone depth (~1.1 mm
noise), which is where the lumps come from. FLAME fitted to the same scan sits
0.3–0.5 mm from it and is smooth and complete, so pulling the lab skin onto
FLAME's surface instead should keep the person's shape and drop the lumps.

## Goals

1. `python flame/hybrid.py <capture id>`: the lab skin fitted to the person with
   the FLAME surface as its target, then the capture photos baked onto it.
2. Side-by-side against the old raw-scan fit (same capture, same settings), with
   numbers: folds, roughness, distance to the real scan, landmark residual.
3. Lab topology unchanged (15,905 skin vertices, faces in order), so the rig and
   later muscle work carry over.

## Non-goals

- Hair, relighting, animation, muscles/Ziva runs, the lab's real UVs (later, on
  the workstation: they live in the Maya scene, not in template_export).
- Changing `pipeline/` (imported only).

## Anti-goals

- A smooth skin that no longer looks like the person (FLAME's average shape
  bleeding through where the scan disagrees): the distance to the real scan is
  reported and must stay near the old fit's.
- Hoodie/hair/background colour on the skin (the face-oval regions from the
  full-FLAME bake apply).

## Approaches

| | What | Trade-off | Picked |
|---|---|---|---|
| **H1** | Lab skin fitted to FLAME surface samples (face region), photos baked onto the lab skin | Keeps the lab head and rig; smooths lumps; FLAME shape where the scan is thin | **Yes** (user, 3 Dec) |
| H2 | FLAME face stitched onto the lab head | Topology changes, rig breaks | No |
| A | Full FLAME head (built earlier) | Bald, plastic, not the lab head | Superseded |

## Design

`flame/hybrid.py`, importing `pipeline.fit_subject.fit_skin` exactly as
`tools/mouth_check.py --preview` does (lab start head, mouth "gap", detail on):

1. `merge_views.merge(views, fixture, lab_skin)` — the capture in the fit frame.
2. FLAME fitted to that merge's landmarks and denoised cloud (`flame.fit.fit_flame`).
3. **Target:** ~60k points sampled on FLAME's surface over the masks `face`,
   `forehead`, `nose`, `lips`, `eye_region` (minus eyeballs), with FLAME's
   normals; they replace `mv["cloud"]` and `mv["cloud_normals"]`. Landmarks,
   validity and the rigid fit stay the capture's.
4. `fit_skin(...)` as today. The old raw-scan fit runs too (`--no-compare` skips it).
5. **UVs (my call):** a cylindrical layout around the head's vertical axis,
   generated per run (the lab skin is a front mask, so it has no wrap seam).
6. Photos baked with `flame.texture.bake` (cameras from landmarks via the fitted
   FLAME, face-oval regions).

Outputs in `runs/<subject>/hybrid/<stamp>_<id>/`: `outputs/skin.obj+mtl+png`,
`outputs/skin_raw.obj` (old fit), `views/compare_<view>.png` (hybrid render |
old fit | photo), `views/turntable.png`, `metrics.json` with both fits'
numbers.

## Measures

For hybrid and raw fits: folded faces (`geo.flipped_faces` vs start), roughness
(median |Laplacian| over seen skin, mm), distance from the **real** denoised
scan to the skin (median, p90), landmark residual. Texture coverage as before.
