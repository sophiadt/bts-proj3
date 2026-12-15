# Error budget: is surface noise what limits the skin mesh?

Measured 2026-12-13 on both s01 captures, skin-only fits from the lab head
(`tools/ablation.py`, `tools/synthetic_bumps.py`, `tools/heatmap.py`; run folders under `runs/`).

## Tolerances against what we measure

| Deliverable | Tolerance that matters | Measured | Verdict |
| --- | --- | --- | --- |
| Skin surface vs the scan | ~1 mm (the sensor's own noise) | scan to skin median 0.61 mm (burst), 0.76 (guided); RMS 1.11 / 2.26 | Met on the burst; the guided RMS is pulled up by the scan's rim |
| Skin mesh resolution | features below ~2 mm are not representable at 1.4-1.9 mm edges | scan points 1.65 mm apart | Limit is the sampling, not the noise |
| Skull dimensions | ~1-2 mm | skull placed with a 6.2 mm median depth residual against the template's skin-to-bone depth | **Not met, and not a noise problem**: the template's depths are not real tissue depths |
| Muscle anchors, on skin the scan saw | ~2-3 mm | anchors follow feature position, not surface distance: held-out landmark median 1.99 mm burst / 1.87 guided (p90 4.3 mm). 95-97% of muscle anchors (weighted) sit on seen skin; Frontalis 87% / 77% seen, 1-2% tethered | **Borderline** (2 mm against 2-3 mm). The 0.61 mm surface distance measures place on the surface, not position on it |
| Anchors on skin the scan never saw (bone and fat) | ~2-3 mm | unseen, tethered skin keeps the start shape: its anchors moved a median 0.14 mm from the similarity-only start, so their error is the template against the subject, ~5.4 mm median (start-head landmark distance). 32% of skull and jaw anchors and 36-40% of fat-piece anchors (weighted) are there; the skin-to-jaw attachments 50-56%, two fat pieces up to 72% | **Not met**; not personalized. Muscles are unaffected (0% unseen) |
| Rig simulates (inverted tets, folded tissue, attachment strain) | no inverted tet; the lab head's own folds and attachments as the reference | 0 inverted and 0 sliver tets in every written scene; `sim_check` passes; DLI folded triangles 0 with the new threshold; volume and attachment WARNs remain (guided: FAIL), set by the face's difference from the lab head | **Met for simulation, open for volume and attachments** |
| Visual smoothness | "looks like skin, not clay" | robust curvature spread 1.40x the lab head's (burst), 1.21x with 40 Taubin iterations | Mostly met; lumps remain around landmarks |

Sensor noise: ~1.1 mm roughness on the burst depth (`tools/compare_depth_noise.py`). The per-pixel
standard deviation across the 16 frames cannot be measured: only their median is saved.

## Which step mattered (burst; guided in brackets)

| Row | RMS mm | nose / brow / cheek / chin median mm | lumpiness vs lab |
| --- | --- | --- | --- |
| landmarks only | 1.98 (2.87) | 0.67 / 1.28 / 1.33 / 1.50 | 1.37x |
| + dense scan | 1.32 (2.40) | 0.61 / 0.98 / 1.11 / 1.23 | 1.24x |
| + detail pass (current) | 1.11 (2.26) | 0.56 / 0.72 / 0.83 / 0.99 | 1.40x |
| + Taubin 40 | 1.12 (2.26) | 0.54 / 0.71 / 0.83 / 0.99 | 1.21x |
| scan denoised with k=16 | 1.05 | 0.44 / 0.68 / 0.75 / 0.87 | 1.59x |
| scan denoised with k=64 | 1.23 | 0.80 / 0.82 / 0.96 / 1.18 | 1.21x |

- The dense scan and the detail pass did the work. Taubin smoothing costs nothing measurable and takes back the
  detail pass's lumpiness; it is justified by these numbers.
- A closer match to the scan is not proof of a better face: the scan is noisy. Hence the synthetic test.

## Synthetic bumps: how much of a feature survives

Known bumps (0.5, 1, 2, 4 mm, ~6 mm across) and a 1 mm ridge on the lab skin, scanned by a virtual camera at the
real intrinsics and distance, noise 0-2 mm, three seeds. Recovered / true height, noise-free and at the burst's
measured ~1 mm noise:

| Setting | sigma 0 | sigma 1.0 | lumpiness at sigma 1 |
| --- | --- | --- | --- |
| current | 0.29-0.41 | 0.30-0.40 | 0.93 |
| Taubin 40 | 0.29-0.41 | 0.30-0.40 | 0.91 |
| scan denoised k=16 | 0.39-0.50 | 0.37-0.49 | 0.99 |
| scan pull 1.0 | 0.33-0.44 | 0.33-0.44 | 0.93 |
| softer fit (k=16, stiffness /10, pull 1.0) | 0.51-0.63 | 0.48-0.60 | 1.07 |

Four placebo sites with nothing added read 0.00 mm, so the numbers are the features, not leakage.

**Reading:** noise up to ~1.5 mm barely changes what is recovered. The ceiling, 30-40% of a feature of any height from
0.5 to 4 mm, is set by the fit's own choices (scan denoising, stiffness, detail-pass gain), not by sensor noise. A
softer fit carries 50-60% for a small rise in lumpiness. Caveat: the truth is built from the lab skin the fit starts
from, so large-scale shape is easier here than on a real face; the noise is white along the ray.

## Conclusion

Surface noise is not what limits the deliverable. Capture quality is good enough for the skin; the limits are the
fit's regularisation (features are flattened to 30-40%) and the template's skin-to-bone depths (skull residual
6.2 mm). Next: decide whether detail finer than ~6 mm matters for the professor's acceptance bar before loosening
the fit; if it does, start from the "softer fit" row and check folds on the real captures.

## Shape check and detail settings (13 Dec 2026)

- **The shape is right.** `tools/reproject.py` renders the fit through the capture's own camera (stored intrinsics,
  the pose the fit was built in). Nose, mouth and eyes land within ~1 mm of the photo (mouth 0.775 of forehead-to-chin
  vs 0.780 in the photo, burst). The same geometry drawn orthographically widens the face edges by 10-15 mm and lifts
  the nose tip ~2.7 mm: the "round, short, high features" look was a projection artefact. The heat maps now use a
  perspective camera at 350 mm. Lens distortion (saved table) shifts the face by at most 3.7-3.9 px of 4032, ~0.5 mm.
- **Why the old metrics missed shape.** Point-to-plane scan distance lets vertices slide along the surface, and the
  landmark residual is in-sample. `tools/heldout.py` holds out 20% of the ~260 fitting landmarks: held-out median 1.99 mm
  (burst) / 1.87 (guided) against 1.15 / 1.10 in-sample and 5.4 / 5.1 for the start head.
- **Scan pull 1.0 fails the held-out check** (2.44 / 2.53 mm) while improving RMS, folds and lumpiness, so it is not an
  improvement. Scan denoise k=16 + Taubin 40: nose to scan 0.56 -> 0.42 mm, folds 212 -> 171 (burst), 337 -> 273 (guided),
  lumpiness unchanged, held-out unchanged. An edge-preserving (bilateral) denoise does not beat it.
- **Width sweep** (`tools/synthetic_bumps.py --widths`, 2 mm bumps, 1 mm noise): the fit keeps ~4% at 2 mm wide, 9% at 4,
  41% at 8, 74% at 16, 84% at 32; half survives at about 9 mm. Candidates shift 8-16 mm by 0.05-0.10; nothing moves
  <= 4 mm (scan sampling and noise).
- **Burst vs guided nose height** (34.2 vs 31.7 mm) is a reference effect: with fixed cheek-landmark patches the front
  views differ by 0.8 mm, and the reference itself moves 1.4-3 mm when side views join. Not comparable as tabulated.
- No pipeline default was changed. `fit_skin` gained `skip_landmarks` and `DENOISE_SIGMA_N` (off) hooks only.

## What the fit personalizes (scope)

The skin fit personalizes the front of the face that the phone saw, from about the hairline to under the jaw,
and out to roughly the line of the ears. On the s01 captures 81% (burst) / 79% (guided) of the skin mesh is seen
by the scan, 6% / 9% is partly tethered, and 12% / 12% is unseen and tethered to the start shape (the lab skin,
scaled; `tools/anchor_coverage.py`). It does **not** personalize the cranium (crown, back and sides of the head),
the ears (the lab skin has none), the neck or the underside of the jaw, or anything beyond the hairline. It does not
measure bone either: skull and jaw are placed from the skin's depth against the template's own skin-to-bone
thickness (6.2 mm median depth residual). A reader should not take the result as a personalized head.

## Anchors on unseen skin

`tools/anchor_coverage.py` takes every attachment with a skin side in `ziva_attachment_weights.json` (every vertex
with weight > 0) and asks where it sits against the fit's own seen / partly tethered / unseen split (tether ramp).
Weighted by attachment weight, burst (guided):

| Anchor type | seen | partly tethered | unseen |
| --- | --- | --- | --- |
| muscle | 97% (95%) | 2% (5%) | 0% (0%) |
| fat pieces | 52% (50%) | 12% (10%) | 36% (40%) |
| bone (skull, jaw) | 54% (52%) | 14% (16%) | 32% (32%) |

Frontalis is mostly on seen skin (87% seen, 12% partly tethered, 1% unseen; guided 77 / 21 / 2): the scan reaches
the hairline, and the partly tethered part is the glabella between the brows, where the scan has a gap. The
unseen anchors are the skin-to-jaw attachments (56% of the jaw's anchor weight is unseen on the burst, 50% on the
guided) and fat pieces `polySurface5` / `polySurface6` (72% / 47% unseen on the burst). The ~5.4 mm figure for them is
measured on seen landmarks; the unseen skin's true difference is unmeasured and may be larger.

## Width check

`tools/widths.py` compares the fit's silhouette, on each landmark pair's row, with the photo's FACE_OVAL pairs
(out of sample: the fit skips those landmarks). Fit minus photo, mm, burst / guided:

| Level | Burst | Guided |
| --- | --- | --- |
| temple (54/284, 21/251) | -2.3, +0.4 | -0.9, -0.9 |
| cheekbone (234/454, 127/356) | +0.6, +2.7 | +0.4, +0.6 |
| jaw angle (172/397, 58/288, 132/361) | +0.5, +2.4, +1.2 | -1.4, +1.4, +1.2 |
| chin (150/379, 136/365) | +5.5, +0.3 | +0.7, -2.6 |
| face aspect (cheekbone width / forehead-to-chin) | 0.718 vs 0.740 | 0.742 vs 0.751 |

Widths agree within about 3 mm except the burst's chin row (+5.5 mm, tethered under-jaw skin), and the burst is 6.4 mm
too tall (silhouette height 181.7 against 175.3 mm). **Correction:** an earlier note said the render's silhouette
sits about 1 mm inside the face oval at the jaw. That was a visual read. Split by skin status, only seen edges sit
slightly inside (median -0.8 mm burst, -1.2 guided); tethered edges reach past the landmarks (+2.7 mm burst).
Samples are small (3-11 per group). The scan mask (`FACE_OUTLINE_SHRINK` = 3% inside the oval) costs width on the
burst (temple -2.3 mm at 3%, +1.4 mm at 0%; jaw angle +0.5 to +3.0) but barely on the guided; mixed, so unchanged. The
photo reference is MediaPipe's own oval, an estimate of the face boundary, not a segmentation.

## Which size of feature the skin carries

A 2 mm bump of each width through the scan and the fit, with 1 mm sensor noise
(`tools/synthetic_bumps.py --widths`, `runs/synthetic_bumps/width_sweep`): the fit keeps 4% of a 2 mm-wide bump,
9% at 4 mm, 41% at 8 mm, 74% at 16 mm and 84% at 32 mm. Half of a feature survives at about 9.6 mm wide with the old
settings and 8.5 mm with the new default (47% at 8 mm, 80% at 16 mm). The nose, about 30 mm wide, keeps 96% of the
scan's height. Noise matters only below about 5 mm. The truth is the lab skin the fit starts from and the noise is
white along the ray, so a real face is a harder test.

## Defaults

Scan denoise k=16 plus 40 Taubin iterations is now the pipeline default (`pipeline/fit_subject.py`, the evidence
beside the constants): nose to scan 0.56 -> 0.42 mm, folds 212 -> 171 (burst) and 337 -> 273 (guided), lumpiness
unchanged, held-out landmark error unchanged (1.96 / 1.90 mm). A full fit of the burst under the new default
(`s01_20261110T212937Z_burst_k16t40`) passes the same tier-1 checks as before (verify WARN as the old fit; mouth OK,
81% of the lab head's opening). `--smooth-skin 0` and `DENOISE_K = 32` reproduce the old fits; the ablation,
held-out and bump tools keep the old settings in their `detail` / `current` rows so published numbers reproduce.

## Why the fit looks lumpy: viewer, landmarks, scan, detail pass (13 Dec 2026)

- **Viewer.** `tools/shading_check.py` renders the untouched lab skin and the fit with the same camera and light. Flat
  shading (each triangle by its own normal) adds about 0.9 grey levels of mesh texture to both (lab 2.07, fit 2.77);
  smooth shading brings them to 1.20 and 1.48. So part of the streaky look was the viewer. The fit is still 1.23x
  (camera light) to 1.43x (raking light) the lab skin's texture with smooth shading: the nasal-root creases and brow
  pinch are geometry.
- **Where it sits.** The global 1.4x lumpiness hides local numbers (robust curvature spread against the lab skin at the
  same size, burst / guided): nasal root 3.2x / 3.1x, forehead 5.8x / 9.4x, cheeks 2.9x / 3.0x. The lab forehead is nearly
  flat, which inflates the ratio there. Before any scan data (landmarks only) they are 2.4x / 3.2x, 3.7x / 4.9x, 1.5x / 1.4x.
- **Landmark pucker is landmark noise, not single-vertex pinning.** Constraining the mean of a vertex patch (1 or 2 rings)
  instead of one vertex changes nothing (nasal root 3.20 -> 3.31 with the scan; 2.36 -> 2.28 without it). Lowering the landmark
  weight does cut the pre-scan lumps (nasal root 2.36 -> 1.68) but worsens held-out position error (weight 10: 2.16 / 2.21 mm,
  weight 5: 2.42 / 2.53 mm against 1.96 / 1.90) and the scan adds the lumps back, so it is not taken.
- **Angle-weighting the scan term** (`ANGLE_POWER`: weight each depth point by cos(view angle)^p, floor 0.05) is not a lumpiness
  fix (global 1.39x -> 1.38x; nasal root 3.20 -> 2.92 at p=1 burst, mixed on the guided; forehead unchanged), but it is the
  first change that improves position on the surface: held-out landmark median 1.96 -> 1.85 -> 1.74 mm at p = 1, 2 (burst) and
  1.90 -> 1.79 -> 1.75 mm (guided), p90 4.20 -> 3.66 mm. It costs RMS (1.07 -> 1.17 mm at p=2) and, on the guided, 7% more folds.
  Neutral for feature recovery in the synthetic bump test. Off by default; the choice of p is open.
- **The detail pass is the dial.** Gain 0 / 0.4 / 0.8 (default) / 1.0 / 1.2, burst: nose to scan 0.56 / 0.50 / 0.42 / 0.40 / 0.40 mm,
  lumpiness 1.17 / 1.25 / 1.39 / 1.47 / 1.56x, forehead 3.65 / 3.75 / 5.79 / 6.38 / 7.21x, folds 160 / 157 / 171 / 187 / 204;
  fraction of a 2 mm bump kept (1 mm noise) at 8 mm wide 0.22 / 0.35 / 0.47 / 0.53 / 0.59, at 16 mm 0.46 / 0.63 / 0.80 / 0.89 / 0.97.
  0.8 is the knee for the nose; wide-feature recovery keeps rising and the forehead pays most. `tools/detail_tradeoff.py` draws it.
  A gain that varies by region (low on the forehead) is now built as a switch (`DETAIL_GAIN_REGIONS`) and measured on seen skin
  only: not adopted, see "Regional detail gain" below. (The forehead figures in this paragraph include unseen skin, so they are
  larger than the seen-only ones there.)
- **Sub-9 mm realism will not come from geometry.** At this floor the fix for the sculpture look is photo-derived normal maps
  on the existing texture bake, not a finer fit. Not done.

## Accuracy and appearance, round two (14 Dec 2026)

Everything below is measured on the two s01 captures; each number comes from a run under `runs/<capture>/<tool>/`.

### Smooth renders, and the stage sheet
`tools/render_fit.draw` now rasterises with a z-buffer and interpolates vertex normals and values (`smooth=True`, the default;
`smooth=False` keeps the old flat look). `tools/stage_sheet.py` shows each stage of the fit with the same camera and light:
start head 1.00x lumpiness, nose 2.22 mm from the scan; landmarks only 1.37x, 0.67 mm; + dense scan 1.24x, 0.61; + detail pass
1.40x, 0.56; + scan denoise k=16 1.59x, 0.44; + Taubin 40 (the default) 1.39x, 0.42.

### Angle weighting (`ANGLE_POWER`, off): the knee is p = 2
Held-out landmark median, burst / guided: none 1.96 / 1.90 mm; p = 1 1.85 / 1.79; p = 2 1.74 / 1.75; p = 3 1.69 / 1.77. Guided folds
273 / 292 / 309 for none / p2 / p3. Whether it lands as a default is decided after the rig checks below.

### Regional detail gain (`DETAIL_GAIN_REGIONS`, off): measured 15 Dec 2026, not adopted
A per-region gain field blended over 8 neighbour averages (`detail.gain_field`). All seven regions at 0.8 reproduce the default skin
byte for byte on both captures (`tests/test_regional_gain.py`). Every region number below is over **seen** skin only
(`pipeline/region_metrics.py`: scanned and not tethered), printed with its coverage; under 60% seen it is marked `insufficient`
(`REGION_COVERAGE_FLOOR`). That replaces the earlier whole-region figures (forehead 5.79x, cheeks 2.86x), which counted tethered
template skin, and is why `jaw` no longer reads 1.02x the lab skin: 14% of it is seen.

- **The regions are smaller than their names.** `forehead` is the thin strip at the hairline, `brow` the band under it, `cheeks` two
  narrow lateral strips; the seven named regions (`detail.PRIORITY`: cheeks > forehead > jaw > brow > chin > nose > lips, disjoint)
  cover 48% of the mesh and 71% of seen skin (burst: nose 27%, lips 16%, brow 13%, cheeks 6%, forehead 3%, chin 3%, jaw 2%; the rest,
  29%, takes the global gain). A regional gain can only change those. `runs/<capture>/regional_gain_sweep/regions_map_*.png`.
- **One region at a time** (others 0.8; burst, guided in brackets; `tools/regional_gain.py sweep`). Gain 0.8 -> 0.4:
  forehead lumpiness 5.44x -> 3.81x (guided 10.76x -> 7.15x, but the guided forehead is 49% seen: insufficient), distance to the scan
  0.84 -> 0.96 mm (1.08 -> 1.15); cheeks 2.82x -> 2.35x (3.23x -> 2.56x), 0.77 -> 0.85 mm (0.97 -> 1.02); nose 0.42 -> 0.49 mm (0.48 -> 0.55),
  nose folds 33 -> 19 (50 -> 34) and whole-skin folds 171 -> 157 (273 -> 257); brow 0.69 -> 0.77 mm; lips lumpiness unchanged on the burst
  (1.57x) but 1.90x -> 1.68x on the guided. Held-out landmark error moves by at most 0.014 mm (burst) and 0.010 mm (guided) for a
  change in any region but the nose; the nose moves it more (burst 1.964 -> 1.985 at gain 0, 1.954 at 1.0; guided 1.896 -> 1.930 and 1.856).
- **Combining.** Forehead 0.4 + cheeks 0.4: RMS 1.07 -> 1.08, folds 171 -> 171, held-out 1.96 -> 1.97 (guided 1.90 -> 1.91). The combined effect
  equals the sum of the single effects (gap 0.0%, regions do not touch). A touching combination (cheeks, nose, lips at 0.4): gaps 0.05% /
  0.2% / 8% (the lips' own effect is 0.001 mm, so the 8% is of nothing). No seam step: the p99 slope of the (combination - global)
  displacement along mesh edges is 0.043 (0.051) mm per mm, `…e01b/views/seam_check.png`.
- **What a lower gain costs in recovered features** (simulated: 2 mm bumps on the lab skin, 1 mm noise, 3 seeds, one region's gain varied;
  `tools/synthetic_bumps.py --regions`, run `runs/synthetic_bumps/region_gain/20261215T025502_f14d`). Going 0.8 -> 0.4, share of a
  16 mm / 8 mm bump kept: nose 0.91 -> 0.77 / 0.69 -> 0.51, cheeks 0.74 -> 0.64 / 0.50 -> 0.42, brow 0.82 -> 0.68 / 0.55 -> 0.43,
  chin 0.87 -> 0.79 / 0.43 -> 0.38, **forehead 1.03 -> 0.93 / 0.52 -> 0.50**, lips 0.79 -> 0.75 / 0.88 -> 0.80; error against a smooth
  truth falls with it (nose 0.30 -> 0.22 mm, forehead 0.17 -> 0.13). The earlier reading that recovery falls in step with gain in every region
  holds for the nose, brow and cheeks, not for the forehead, where an 8 mm bump is 0.48 at gain 0 and 0.52 at 0.8. The jaw panel (14% seen) is
  not a measurement.
- **The gate: is the detail there signal or noise?** (`tools/regional_gain.py reliability`; the user's choice of gate.) Split the scan into two
  interleaved halves, fit each with and without the detail pass, correlate the detail displacement along the normals, Spearman-Brown to
  the full scan. R_half, burst / guided: nose 0.87 / 0.79, lips 0.86 / 0.91, brow 0.96 / 0.92, cheeks 0.97 / 0.95, forehead 0.96 / 0.82
  (the guided forehead is 37% seen: insufficient); jaw (13% seen) and chin (50% / 56% seen) are insufficient on both. Fine-scale part
  (the displacement minus 6 neighbour-average passes, added after the first result and not gating): 0.82-0.95 on the burst, 0.72-0.95 on the
  guided. The pre-registered rule would give g = min(0.8, 0.8 R_r / R_nose) = 0.8 everywhere (every region's R is above the nose's, within rounding of
  it (burst lips 0.86 against 0.87), or insufficient): **nothing to lower**.
- **Why that does not prove the detail is real.** R bounds random error only: both halves come from one session, sensor and pose, so a
  systematic pattern (the forehead banding in the renders is the candidate) is reproduced by both and raises R. Three synthetic controls
  (3 seeds, same code, `…/regional_gain_controls/20261215T020320_2c22`): positive (real bumps) R 0.79-0.97 (nose 0.89-0.92); negative
  (smooth truth, noise only) R -0.60 to 0.57 (nose 0.10-0.32); banding (stripes along the rays, no structure) R up to 0.6-0.8 in several
  regions (forehead -0.57 to 0.76, nose 0.08 to 0.63). **The test is counted invalid at the nose**: its negative control reads up to
  0.32 against the 0.3 limit set in advance, so the rule's ratio was not applied. The banding flag (gradient-orientation coherence)
  did not separate the banding control from the other controls in any region, so it has no threshold: no flag raised means nothing.
- **Across sessions.** The same detail displacement from the burst and the guided fit, vertex by vertex: nose 0.64, chin 0.74, jaw 0.58,
  brow 0.53, cheeks 0.50, lips 0.29, **forehead 0.07**. The sessions differ in expression, so this is a lower bound, but the forehead
  is reproducible inside a session and not across them: an artefact tied to a session and a real expression difference cannot be told apart yet.
- **Raw depth, for banding** (`tools/depth_banding.py`: quadratic detrend, high-pass at 6 px, 2D FFT against a permuted-values null, wall patch as
  a control). Burst: 0 of 11 face windows above the null; guided: 1 of 13 (right view, nose, 4.3 mm wavelength, in no other view). The
  detection limit is poor: the whole-face window sees injected stripes of about 0.3-1 mm at 6-20 px, the forehead window (it only fits wavelengths under
  9-13 px) sees 0.5-1 mm at up to 10 px and nothing at 14-20 px, and the wall patch controls the pattern, not the amplitude (depth noise
  rises with distance squared). So no periodic pattern above chance at detectable amplitudes; faint, or wide (15 mm and more), banding is not excluded.
  The band-stop switch of the plan (`detail.BAND_STOP`) is not built because nothing flagged.
- **Decision.** Not adopted; `DETAIL_GAIN_REGIONS` stays `None`. The gate finds nothing to lower, the test is not valid at the nose, and the
  forehead's cross-session figure is unresolved. No default changed, so the rig checks (Track C) were not rerun. **Open, the lab's call:** the
  price list says forehead 0.4 is the cheap one (lumpiness -30%, +0.12 mm to the scan, a 16 mm bump 0.10 lower, an 8 mm bump 0.02 lower); that is
  an argument about appearance, not reproducibility, and the lab forehead is nearly flat (curvature close to zero), so its ratio is a direction.
  What would settle the forehead: a capture from a different day and pose, to turn the cross-session 0.07 into a clean answer.

### Union of the burst and guided sessions (`tools/merge_captures.py`, `tools/coverage_map.py`)
The sessions are different expressions: blendshape vectors differ by L2 0.46 with 7 of 52 scores moving more than 0.1 (jawOpen
0.089 -> 0.189, browOuterUpRight 0.38 -> 0.16, eye-look-up +0.15); the lips are closed in both (inner lip gap 0.3 vs 0.6 mm), and
the chin landmark's depth is unreliable on most poses, so the jaw cannot be compared by nose-to-chin. Registered on the upper face
only, the extra views sit within 0.6 mm of the burst front below the mouth (0.0-0.1 above), ICP rms about 1.8-2.0 mm.
Result: unseen skin 12.4% -> 11.5%, skin-to-jaw attachments 56% -> 51% unseen, `polySurface5/6` 71% / 47% -> 66% / 50%; the front
face does not pay (RMS 1.07 -> 1.08, folds 171 -> 169, lumpiness 1.39x -> 1.38x, held-out 1.96 -> 1.96 mm). So the union is safe and
nearly useless: the guided poses look from the same angles as the burst's. The nose-height reference moves 2.2-2.8 mm with the union
(40.1 -> 42.3 / 42.9), the same sensitivity as before. The skin that is missing needs new angles (`captures/README.md`).

### Extrapolating unseen skin (`UNSEEN_MODE`, off): negative
Affine or quadratic model of the seen skin's displacement as the target for unseen skin. Seen-skin gate (burst): RMS 1.07 / 1.06 / 1.05
for tether / affine / quadratic, chin 0.90 / 0.95 / 0.90 mm, folds 171 / 173 / 178. Cross-validation on seen skin hidden beside the
real unseen region (the one place with ground truth), median error against the fit that saw it, tether / affine / quadratic:
16 mm band 0.53 / 4.71 / 3.19 mm (burst), 0.76 / 5.66 / 4.40 (guided); 24 mm band 1.62 / 6.05 / 4.92 and 1.88 / 6.89 / 6.05. The
extrapolation is 3 to 9 times worse than leaving the periphery at the start shape: the lab skin already agrees with the subject to
0.5-1.9 mm out there, and the front face's large displacement does not extend. Not adopted; it also moves unseen anchors a median
6 mm for no demonstrated gain.

### The skull "residual" is not a skull error (`tools/skull_residuals.py`)
It is what one similarity cannot follow of the fitted skin's change. Median 6.45 / 6.55 mm (burst / guided), p5 2.5, p95 12.6, IQR over
median 0.66 (not tight); neighbouring targets share a direction (cosine 0.73) but an affine map of the residual vectors takes it only
to 6.42 / 6.13 and a quadratic to 5.89 / 5.58. By region: brow 8.7 / 7.3, cheeks 7.6 / 8.9, nose 6.0 / 5.7, chin 5.4 / 4.9, lips
4.9 / 4.6, forehead 2.8 / 3.3. So a scalar or rigid correction will not do and a smooth global one barely helps; the local brow and
cheek differences (skin the person has more or less of over a rigid bone) are what is left. Nothing here measures bone. Published
soft-tissue depth tables would give expected thickness at landmarks; their values must be taken from the cited sources, and none is
in the repo, so this stops at the diagnosis.

### Detail shading from the photo (`tools/skin_detail.py`): shading, not measurement
A bump field from the photo's fine-scale luminance (difference of Gaussians, broad lighting removed) perturbing the render's normals.
It is derived from the photo's own lighting: a pore reads dark because of occlusion and the capture's light, and the normals are
perturbed from that, darkening it a second time. It looks right in the capture's light and is wrong by construction under another,
which the second-light panel shows on purpose. A UV-space map waits on a UV export of the lab skin.

### Landmarks averaged over the burst (B2)
`pipeline/capture.py` reads `<pose>_landmarks_burst_2d.json` when the app writes it (median of the frames' 2D landmarks, lifted once
against the merged depth: the jitter is in the pixel position, the depth is already a 16-frame median); tested on a synthetic
burst (16 frames cut the mean jitter by more than half and recover the jitter's size). No capture has the file yet: the app change
is written, untested, on the branch `app-capture-ux`.

### Does the rig simulate? (`rig/tet_health.py`, `rig/sim_check.py`, `tools/rig_health.py`)
The budget had six rows about surfaces and none about the deliverable. `zTet.oMesh` holds each tissue's tets (zQuery has no tet
flag); reading it needs the plug touched first, and the faces group four to a tet, whose outward winding gives the orientation.
The untouched lab scene: 6,438 tets, 0 inverted, every tet of the same quality (0.93), because the tet mesh is a coarse regular
lattice (tetSize 26.4 in absolute units: the 0.74-scale head gets about half as many). Written scenes, burst / guided:

| | default | lower affine fallback (now the default) | angle weighting p=2 |
| --- | --- | --- | --- |
| tets, inverted, slivers | 3,329 / 3,265, 0, 0 | 3,303 / 3,253, 0, 0 | 3,346 / 3,297, 0, 0 |
| DepressorLabiiInferioris l/r folded surface triangles | 2.4% / 3.5% (guided 4.0% / 0) | 0 / 0 (guided 0 / 0) | 3.6% / 3.2% (guided 4.6% / 0) |
| DLI l/r volume change vs lab x s^3 | 0.53 / 0.54 (guided 0.38 / 0.56) | 0.38 / 0.39 (guided 0.35 / 0.56) | 0.59 / 0.52 (guided 0.38 / 0.55) |
| Mentalis vertices in bone over the lab head's | 173 (170) | 173 (170) | 158 (152) |
| zAttachment39 (Temporalis r to skull) off / far | 44% / 4.3% (guided 51% / 16%) | same | 44% / 5.1% (guided 49% / 15%) |
| sim_check; worst speed ratio against the lab head | pass; 3.24 (2.26) | pass; 3.24 (2.26) | pass; 5.72 (2.28) |
| verify verdict | warn: elements, volume, penetration, attachments (guided fail: volume, attachments) | warn without `elements` (guided fail: volume, attachments) | as default |

- **Folded surface triangles are not inverted tets.** The tet mesh is a coarse lattice that the surface folds do not touch: 0 inverted
  and 0 sliver tets in every written scene, and `sim_check` passes. The three WARN bodies are a surface-quality issue, not a
  simulation failure.
- **Adopted: `volumetric.AFFINE_FALLBACK_FLIPS` 0.05 -> 0.02.** Only the two DLI muscles change (they sat at 2.4-4.0%, just under the old limit);
  nothing else in any body's folds, volume or penetration moves; the Maya check passes on both captures. Its evidence is beside the constant.
- **Not adopted: angle weighting at p=2.** It gains 11% on the held-out landmark error (burst) but, against the rule of no figure worse by more
  than 10%, the burst's zAttachment39 far share goes 4.3% -> 5.1%, DLI-left volume change 0.53 -> 0.59 and the worst speed ratio 3.24 -> 5.72
  (still under `sim_check`'s absolute limit). Combined with the lower threshold the guided capture improves everywhere and the burst still has
  zAttachment39 far 4.3% -> 5.1% and DLI-left volume 0.38 -> 0.42. It stays a named switch (`--angle-power`, `ANGLE_POWER`); whether 0.8 of a
  percentage point of far-attached vertices is worth 0.2 mm of held-out position is a call for the lab.
- **Not adopted: a wider bone push-out** (`--push-lab-overlap 0.5`): Mentalis penetration 173 -> 0 and the `penetration` check passes, but small new
  folds appear in four muscles including the lip muscle (OrbicularisOris 0.4%), which has a history here and has not been run through the mouth gate in Maya.
- **What still fails:** volume (a DLI at 0.6 of the lab head's volume once scaled; on the guided capture a cheek muscle at 1.74x) and attachments
  (zAttachment39, Temporalis r to the skull, 44% of its vertices off the lab head's rest distance, worst 10-14 mm). Those follow the fitted
  face's difference from the lab head, and the lab's rebinding (step 3) is the place to settle them.
