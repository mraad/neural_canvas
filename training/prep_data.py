"""Turn the downloaded stroke datasets into padded segment arrays for training (runs on the GPU box).

    python prep_data.py DATA_DIR      # writes DATA_DIR/strokes.npz

Inputs in DATA_DIR (see training/README.md for the download commands):
  mnist.npz                            MNIST images and labels
  dejong/sequences/*-points.txt        MNIST digits as pen strokes (de Jong 2016), same order as MNIST
  pendigits/pendigits-orig.{tra,tes}.Z UCI pen-based digits, real tablet strokes from 44 writers

Output arrays (segments x0, y0, x1, y1 in each dataset's own coordinates; strokes_to_input() rescales):
  dj_train_seg/mask/y   de Jong strokes for MNIST train images 0..53999
  dj_val_seg/mask/y     de Jong strokes for MNIST train images 54000..59999 (model selection)
  dj_test_seg/mask/y    de Jong strokes for the MNIST test images
  pen_val_seg/mask/y    pendigits .tra file, 30 writers: real pen input, used to pick runs
  pen_test_seg/mask/y   pendigits .tes file, 14 other writers: real pen input, final test only
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strokes import strokes_to_input, strokes_to_segments  # noqa: E402


def read_dejong(path):
    strokes, cur = [], []
    for line in path.read_text().splitlines()[1:]:
        x, y = map(int, line.split(","))
        if x < 0:
            if cur:
                strokes.append(cur)
            cur = []
        else:
            cur.append((x, y))
    if cur:
        strokes.append(cur)
    return strokes


def read_unipen(path):
    """UNIPEN digits: .SEGMENT DIGIT ... "label", then .PEN_DOWN / .PEN_UP blocks of 'x y' lines."""
    text = subprocess.run(["gzip", "-dc", str(path)], capture_output=True, check=True).stdout.decode()
    out, label, strokes, cur, down = [], None, [], [], False

    def flush():
        if label is not None and strokes:
            out.append((strokes, label))

    for line in text.splitlines():
        line = line.strip()
        m = re.match(r'\.SEGMENT DIGIT .*"(\d)"', line)
        if m:
            flush()
            label, strokes = int(m.group(1)), []
        elif line.startswith(".PEN_DOWN"):
            down, cur = True, []
        elif line.startswith(".PEN_UP"):
            down = False
            if cur:
                strokes.append(cur)
        elif down and line and not line.startswith("."):
            x, y = map(int, line.split()[:2])
            cur.append((x, y))
    flush()
    return out


def pack(drawings):
    segs = [strokes_to_segments(d) for d in drawings]
    S = max(len(s) for s in segs)
    seg = np.zeros((len(segs), S, 4), np.float32)
    mask = np.zeros((len(segs), S), bool)
    for i, s in enumerate(segs):
        seg[i, :len(s)] = s
        mask[i, :len(s)] = True
    return seg, mask


def main():
    d = Path(sys.argv[1])
    mn = np.load(d / "mnist.npz")
    seq = d / "dejong/sequences"
    dj_train = [read_dejong(seq / f"trainimg-{i}-points.txt") for i in range(60000)]
    dj_test = [read_dejong(seq / f"testimg-{i}-points.txt") for i in range(10000)]
    print("de Jong:", len(dj_train), len(dj_test), "max segments", max(len(strokes_to_segments(s)) for s in dj_train))

    # Sanity check: rendered strokes should resemble the matching MNIST image.
    corr = np.mean([np.corrcoef(strokes_to_input(dj_train[i]).ravel(), mn["x_train"][i].ravel())[0, 1] for i in range(200)])
    print(f"de Jong vs MNIST image correlation (first 200): {corr:.2f}")

    pen_tra = read_unipen(d / "pendigits/pendigits-orig.tra.Z")
    pen_tes = read_unipen(d / "pendigits/pendigits-orig.tes.Z")
    pen = pen_tra + pen_tes
    # The tablet's y axis direction is not documented: keep the orientation the current Model 2 reads better.
    import json
    w = json.loads((Path(__file__).resolve().parent.parent / "models/model_2/mnist_model_2.json").read_text())
    W = [(np.array(w[f"L{i}"]), np.array(w[f"b{i}"])) for i in (1, 2, 3)]

    def m2_acc(sample):
        a = np.stack([strokes_to_input(s).ravel() for s, _ in sample]).T
        for i, (Wi, bi) in enumerate(W):
            a = Wi @ a + bi
            a = np.maximum(a, 0) if i < 2 else a
        return (a.argmax(0) == np.array([lab for _, lab in sample])).mean()

    flip = lambda s: [[(x, -y) for x, y in st] for st in s]  # noqa: E731
    probe = pen[::25]
    acc_as_is, acc_flip = m2_acc(probe), m2_acc([(flip(s), lab) for s, lab in probe])
    print(f"pendigits orientation check (Model 2 accuracy): as is {acc_as_is:.2f}, y flipped {acc_flip:.2f}")
    if acc_flip > acc_as_is:
        pen_tra = [(flip(s), lab) for s, lab in pen_tra]
        pen_tes = [(flip(s), lab) for s, lab in pen_tes]
    print("pendigits: val", len(pen_tra), "test", len(pen_tes))

    out = {}
    for name, drawings, y in [
        ("dj_train", dj_train[:54000], mn["y_train"][:54000]),
        ("dj_val", dj_train[54000:], mn["y_train"][54000:]),
        ("dj_test", dj_test, mn["y_test"]),
        ("pen_val", [s for s, _ in pen_tra], np.array([lab for _, lab in pen_tra])),
        ("pen_test", [s for s, _ in pen_tes], np.array([lab for _, lab in pen_tes])),
    ]:
        seg, mask = pack(drawings)
        out[f"{name}_seg"], out[f"{name}_mask"], out[f"{name}_y"] = seg, mask, np.asarray(y, np.int32)
        print(name, seg.shape)
    np.savez_compressed(d / "strokes.npz", **out)
    print("wrote", d / "strokes.npz")


if __name__ == "__main__":
    main()
