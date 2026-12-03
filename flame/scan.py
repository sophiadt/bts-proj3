"""The capture's merged, cleaned scan in the lab fit frame, for the FLAME fit.

Reuses the lab-head pipeline's view merging unchanged: face-oval depth only,
turned views bent onto the front, then the scan smoothed (denoise_cloud, k=32).
The fit frame is the capture with the rigid part undone: real mm, Y-up, face
toward -Z.
"""
from dataclasses import dataclass, field

import numpy as np

from pipeline import capture as cap
from pipeline import fixture as fx
from pipeline import merge_views, nonrigid
from pipeline.fit_subject import load_template_bodies

DENOISE_K = 32


@dataclass
class Scan:
    capture_id: str
    views: dict
    landmarks: np.ndarray          # (478,3) fit frame mm, front view
    valid: np.ndarray              # (478,) bool
    cloud: np.ndarray              # (M,3) denoised
    cloud_normals: np.ndarray      # (M,3)
    per_view: dict = field(default_factory=dict)


def load_scan(capture):
    folder = cap.resolve_capture(capture)
    views = cap.load_capture(folder)
    bodies, _, _ = load_template_bodies()
    mv = merge_views.merge(views, fx.load_fixture(), bodies[fx.SKIN]["out"])
    return Scan(capture_id=cap.capture_id(folder), views=views,
                landmarks=np.asarray(mv["landmarks"], dtype=np.float64),
                valid=np.asarray(mv["valid"], dtype=bool),
                cloud=nonrigid.denoise_cloud(mv["cloud"], DENOISE_K),
                cloud_normals=np.asarray(mv["cloud_normals"], dtype=np.float64),
                per_view=mv["per_view"])
