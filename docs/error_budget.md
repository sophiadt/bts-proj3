# Error budget: is surface noise what limits the skin mesh?

Measured 2026-12-13 on both s01 captures, skin-only fits from the lab head
(`tools/ablation.py`, `tools/synthetic_bumps.py`, `tools/heatmap.py`; run folders under `runs/`).

## Tolerances against what we measure

| Deliverable | Tolerance that matters | Measured | Verdict |
| --- | --- | --- | --- |
| Skin surface vs the scan | ~1 mm (the sensor's own noise) | scan to skin median 0.61 mm (burst), 0.76 (guided); RMS 1.11 / 2.26 | Met on the burst; the guided RMS is pulled up by the scan's rim |
| Skin mesh resolution | features below ~2 mm are not representable at 1.4-1.9 mm edges | scan points 1.65 mm apart | Limit is the sampling, not the noise |
| Skull dimensions | ~1-2 mm | skull placed with a 6.2 mm median depth residual against the template's skin-to-bone depth | **Not met, and not a noise problem**: the template's depths are not real tissue depths |
| Muscle anchors | ~2-3 mm | follow the skin field; skin matches the scan to 0.6 mm | Met as far as the skin is concerned |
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
