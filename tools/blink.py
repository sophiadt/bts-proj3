"""Alternate two images of the same view into a looping GIF, so small differences jump out.

    python tools/blink.py before.png after.png out.gif [--ms 700]

Flipping between a before and an after picture shows change far better than putting them side by
side. Use it on two heat maps (tools/heatmap.py) or two renders from the same camera. The second
image is resized to the first's size; a small caption names which one is showing. Needs Pillow.
"""
import argparse

from PIL import Image, ImageDraw


def blink(first, second, out, ms=700, labels=("A", "B")):
    a = Image.open(first).convert("RGB")
    b = Image.open(second).convert("RGB").resize(a.size)
    frames = []
    for img, label in ((a, labels[0]), (b, labels[1])):
        f = img.copy()
        ImageDraw.Draw(f).text((8, 8), label, fill=(20, 20, 20))
        frames.append(f)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=ms, loop=0)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("out")
    ap.add_argument("--ms", type=int, default=700)
    ap.add_argument("--labels", nargs=2, default=("A", "B"))
    args = ap.parse_args(argv)
    print("wrote", blink(args.first, args.second, args.out, args.ms, args.labels))


if __name__ == "__main__":
    main()
