# Capture app: quality checks, coverage, review and 3D preview

**UNTESTED.** Written on a Windows machine with no Xcode, no Mac and no phone. Nothing here has been compiled, run or tried
on a device. The branch is for the partner's Mac build: expect to fix compile errors, then run the checklist at the end
before trusting any of it. The pipeline side that reads the new files is on `main` and is tested
(`pipeline/capture.py`, `tools/coverage_map.py`).

## What was added

| File | What |
| --- | --- |
| `CaptureQA.swift` (new) | `CaptureQA.analyse`: judges one pose from its lifted landmarks and merged depth, with no registration or merge. `PoseQA`, `PoseReview`, `CloudPreviewData`, the region list, `GuidedStage`, `readiness` (the live check for a pose), `advice(missing:)` and a thinned point cloud for the preview |
| `CaptureViews.swift` (new) | `DistanceBand`, `GhostHead` (face guide and the pose's ghost head), `CoverageStrip`, `ReviewCard`, `SessionPanel`, `CloudPreviewScreen` and `CloudPreview` (SceneKit) |
| `CameraManager.swift` | live distance; per-pose QA into `meta.json` (`"qa"`); the burst's live 2D landmarks into `<pose>_landmarks_burst_2d.json`; session coverage, review lines and clouds; the guided-session state machine (`GuidedStage`, `captureNow`, `keepPose`, `retakeCurrent`, `retakePose`, `addPose`, `finishSession`, `cancelSession`) |
| `ContentView.swift` | the distance meter, the face guide, the coverage strip, `SessionPanel` (one panel per stage) and the 3D sheet |

The Xcode project uses a synchronized folder group, so the two new files are included without editing the `.pbxproj`.

## Files the pipeline now reads

- `meta.json` gains `"qa"`: `valid_depth_fraction`, `region_share` (forehead, nose, mouth, chin, right/left cheek, right/left jaw,
  under jaw), `landmarks_with_depth`, `face_in_frame`, `distance_mm`, `distance_band_mm`, `in_distance_band`, `yaw_deg`,
  `lip_gap_mm`, `jaw_open_score`, `quiet`, `ok`, `verdict`.
- `<pose>_landmarks_burst_2d.json`: `{"format": 1, "frames": N, "landmarks_2d": [[[x, y] x 478] x N], "convention": ...}`, the
  live MediaPipe landmarks (normalised x, y as the app reads them) of every frame processed while the burst's 16 depth frames were
  collected. `pipeline/capture.py` (`View._use_burst_landmarks`) takes their median over the frames and lifts it once against the
  merged depth, because the jitter that pins a single-frame landmark is in the pixel position and the depth is already a 16-frame
  median. Absent file: nothing changes.

## Where this differs from what was asked, and why

- **Record mode already saves raw RGB and depth** (the RAW toggle, `raw/frame_NNNNN_*`, a bounded writer queue, a dropped-frame
  count, every 2nd frame). So "unify record with the photo path" shrank to adding what a recording lacked in `recording_meta.json`
  (`distance_mm_median`, `frames_with_face`). Its file layout is left alone: `splat/prep.py` reads it.
- **Blendshapes are already written** to `meta.json`. The QA uses `jawOpen` only together with the lip gap in mm from the
  landmarks (the project does not trust blendshape scores in absolute terms: hooded eyes read as squinting).
- **The distance band is 300 to 380 mm**, from the two s01 captures (nose 322 to 349 mm, face median 350 to 368 mm on all six
  poses), not from any manual. Widen it only with measured captures.
- **The guided flow is paced by the person, not by a countdown** (replaces the fixed 4-second countdown per pose). Per pose:
  1. *Positioning*: the live view is judged against the pose (`CaptureQA.readiness`): whole face in frame, nose inside the
     300 to 380 mm band, turn (front under 12 degrees, left and right between 20 and 55), lips together (gap under 3 mm). The panel
     says the one thing to change ("Move the phone back", "Turn your head more to your left", ...). When everything holds for 1 s
     the burst is taken by itself (a bar fills during the hold); **Capture now** takes it at once, and the "Shoot by itself" switch
     turns the auto shot off. Nothing can trap the person: a pose that never reads as ready is taken with the button.
  2. *Capturing*: the 16-frame depth burst, as before.
  3. *Reviewing*: the verdict on that pose, with **Look at it in 3D** (the point cloud and MediaPipe's mesh for that pose; opening
     it stops the auto-keep, so Keep or Retake is then your call). A clean shot is kept after 1.8 s unless **Retake** is tapped; a
     poor one waits for **Keep** or **Retake**. The camera keeps running under the card: no modal.
  4. After the last pose, the *summary*: every pose with its verdict and a Retake button, an "Add" button for an under-jaw or
     forehead pose when the coverage strip shows a gap, the 3D look, and **Finish and save**. `capture.json` and the zip are
     written only at Finish (and rewritten if the session is reopened), so retakes cost nothing and nothing is zipped twice.
  A retake or an added pose returns to the summary. Cancel leaves the folder with the poses taken so far on the phone, without a zip.
  Extra poses are extra views (`up`, `down`) in `capture.json`; the pipeline registers any non-front view by ICP.
- **The turn is judged by its size only**: the sign of the eye-line angle is not trusted in the live check (the pipeline's mirror
  check judges left from right afterwards), so "left" and "right" are told apart by the person following the instruction, not by the app.
- **Per-frame landmarks come from the live 640 px video landmarker**, not from running the full-resolution detector on 16 frames
  (which would mean holding 16 camera buffers). They may differ systematically from the single full-resolution detection. Before
  using the averaged landmarks for a fit, compare them with the single-frame ones on a real capture
  (`landmarks_single_frame` is kept on the `View`).
- **The 3D look is of the capture, not the fit**: the fit runs in the pipeline, not on the phone.
- **Under-jaw coverage** is judged in a window just below the chin landmark, in the depth map's own axes (the landscape sensor lies
  on its side, so "below the chin" is larger column index). The chin landmark's depth is unreliable on most poses, so the window
  also requires depth within 40 mm of it. This heuristic is the least certain part.

## Checklist for the first build

1. It compiles (new files `CaptureQA.swift`, `CaptureViews.swift`; edits in `CameraManager.swift`, `ContentView.swift`).
2. Live: the distance meter tracks the nose; green inside 300 to 380 mm.
3. A guided capture still produces the same files as before, plus `meta.json["qa"]` and `<pose>_landmarks_burst_2d.json` (3 or more frames). Written files per pose: `front_*`, `left_*`, `right_*`, then `capture.json` and the zip at Finish.
4. The coverage strip fills as poses finish; a pose with the mouth open or the face too far shows the right verdict.
5. The flow: the hint changes as you move (too close, too far, turn more, mouth open) and the bar fills only while ready; the shot
   fires after about 1 s; a clean pose is kept by itself; Retake on the review card and from the summary replaces that pose's files;
   Add pose appears only when a region is uncovered; Finish writes one zip with the right `views`; Cancel leaves no zip. Check the
   thresholds (yaw 12 / 20 to 55 degrees, lip gap 3 mm, 1 s hold) feel right and move them in `CaptureQA.readiness` if not.
6. The 3D sheet shows the cloud and the wireframe upright and un-mirrored (the right eye on the viewer's left), and orbit, pinch and
   double-tap reset work.
7. Photo mode and record mode behave as before.
8. Run `python tools/ingest_capture.py` on the zip and `mayapy tools/coverage_map.py <id>`.
