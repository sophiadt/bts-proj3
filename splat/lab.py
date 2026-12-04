"""The head splat driven by the lab (Ziva) skin.

The subject's fitted lab skin (15,905 vertices, lab topology, lab frame, mm) is moved onto the splat
by the same similarity that moved the burst capture's FLAME fit onto the record capture's reference
frame (the hybrid run fitted both in one frame). Each splat is bound to its nearest skin triangle
(splat/bind.py); a skin animation then carries the splats with it.

Animation: the Ziva frames saved by rig/ui_smoke_test.py. Until the fitted head's own frames are
exported from the workstation, the generic lab head's ("not even you", anim_ui_generic.npz) are
transferred: their displacements from the rest frame, scaled by the fit's scale_vs_lab_head, added
to the subject's skin.
"""
import argparse
import json
from pathlib import Path

import numpy as np

REST_FRAME = 14              # last frame before the UI's phoneme keys (rig/write_rest.py --ui-ready)


def fit_change(old, new):
    """(s, R, t) taking points in the frame of FLAME fit `old` to the frame of fit `new`
    (same FLAME shape; each fit maps canonical v to scale * R v + t)."""
    s = float(new["scale"]) / float(old["scale"])
    R = np.asarray(new["R"]) @ np.asarray(old["R"]).T
    return s, R, np.asarray(new["t"], float) - s * R @ np.asarray(old["t"], float)


def transfer_motion(rest, frames, generic_rest, scale):
    """(T,n,3): the subject's rest skin moved by the generic head's displacements, scaled."""
    return np.asarray(rest, float)[None] + scale * (np.asarray(frames, float) - np.asarray(generic_rest, float)[None])


def _scale_vs_lab_head(report):
    def find(d):
        if isinstance(d, dict):
            if "scale_vs_lab_head" in d:
                return d["scale_vs_lab_head"]
            for v in d.values():
                r = find(v)
                if r is not None:
                    return r
        return None
    return float(find(json.loads(Path(report).read_text())))


def main(argv=None):
    from PIL import Image
    from flame import assets
    from flame.model import find_flame_files, load_flame
    from splat import bind, persona, render
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ply")
    ap.add_argument("subject", help="template_export/subjects/<id> of the fitted lab head")
    ap.add_argument("hybrid_fit", help="flame_fit.npz of the hybrid run on the same capture (lab frame)")
    ap.add_argument("placed_fit", help="that FLAME fit placed on the splat (splat/avatar.py)")
    ap.add_argument("out")
    ap.add_argument("--anim", default="template_export/anim_ui_generic.npz",
                    help="Ziva skin frames (T,15905,3) mm; the generic head's are transferred")
    ap.add_argument("--own", action="store_true", help="--anim holds the fitted head's own frames")
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="default: every 4th from the rest")
    ap.add_argument("--yaw", type=float, default=-15.0)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--capture", help="record capture id: draw the room and still body (needs --dataset)")
    ap.add_argument("--dataset")
    a = ap.parse_args(argv)

    sub = Path(a.subject)
    skin = np.load(sub / "skin_fit_output.npz")
    rest, F = skin["vertices"], skin["faces"]
    anim = np.load(a.anim)["skin"]
    frames = anim if a.own else transfer_motion(rest, anim, anim[REST_FRAME], _scale_vs_lab_head(sub / "report.json"))
    s_, R_, t_ = fit_change(np.load(a.hybrid_fit), np.load(a.placed_fit))
    to_splat = lambda V: (s_ * V @ R_.T + t_) * persona.M_PER_MM

    placed = np.load(a.placed_fit)
    model = load_flame(find_flame_files()["model"])
    Ff = np.asarray(model.faces)
    Vf = placed["scale"] * model.vertices(shape=placed["shape"], expr=placed["expr"], pose=placed["pose"]) \
        @ np.asarray(placed["R"]).T + placed["t"]
    Rh, centre = persona.head_frame(Vf, Ff, assets.load_mp_embedding(find_flame_files()["mp_embedding"]))
    centre = centre * persona.M_PER_MM
    s = persona.clean(render.load_ply(a.ply), Vf * persona.M_PER_MM, Ff)
    V0 = to_splat(rest)
    b = bind.bind(s, V0, F)
    near = np.linalg.norm(s["means"] - bind.deform(b, s, V0)["means"], axis=1).max()
    print("bound {} splats to the lab skin (round trip {:.2e} m)".format(len(s["means"]), near), flush=True)

    body_mesh = room = None
    if a.capture:
        from splat import body
        body_mesh = body.from_capture(a.capture, a.dataset)
        photo, person = body.reference_photo(a.capture, a.dataset)
        room = persona.room_fill(np.rot90(photo / 255.0, k=-1), np.rot90(person, k=-1), blur_px=max(photo.shape) / 300.0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    h = round(a.width * 1.25)
    picks = a.frames if a.frames else list(range(REST_FRAME, len(frames), 4))
    tiles = []
    for i in picks:
        si = bind.deform(b, s, to_splat(frames[i]))
        if room is not None:
            img = persona.portrait_in_room(si, body_mesh, Rh, centre, a.yaw, room, a.width, h)
        else:
            K, R, t = persona.portrait_camera(centre, Rh, a.yaw, a.width, h)
            img, _ = render.render(si, K, R, t, a.width, h)
        im = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
        Image.fromarray(im).save(out / "frame_{:03d}.png".format(i))
        tiles.append(Image.fromarray(im))
        print("frame", i, "max skin move {:.1f} mm".format(np.linalg.norm(frames[i] - rest, axis=1).max()), flush=True)
    tiles[0].save(out / "speak.gif", save_all=True, append_images=tiles[1:], duration=120, loop=0)


if __name__ == "__main__":
    main()
