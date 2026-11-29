"""Arabic (MADBase) and Persian (Hoda) digit images -> training arrays for Models 3 and 4 (GPU box).

    python prep_images.py DATA_DIR       # writes DATA_DIR/arabic.npz and DATA_DIR/persian.npz

Neither dataset has pen strokes, so each image is also turned into strokes: the digit is thinned to a
one-pixel skeleton (Zhang-Suen) and neighbouring skeleton pixels become line segments. train_jax.py
draws those with the board's rasterizer, which gives board-like input of the board's stroke width.

Per dataset, as in prep_data.py:
  img_train, img_y, img_test, img_test_y   images in MNIST format (fit to 20x20, center of mass centered)
  st_{train,val,test}_{seg,mask,y}         skeleton segments; the last 10% of the training set is val
Licences: MADBase is offered free of charge (no licence stated); Hoda is for research and
non-commercial use only.
"""

import io
import struct
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

BOX = 40        # images are fitted into a BOX x BOX square before thinning
MAX_SEG = 256


def read_madbase(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path).to_pydict()
    imgs = [np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("L"), np.float32) / 255.0 for im in t["image"]]
    return imgs, np.array(t["label"], np.int32)


def read_hoda(path):
    """Port of HodaDatasetReader.read_hoda_cdb (run-length encoded binary images of varying size)."""
    data = Path(path).read_bytes()
    H, W = struct.unpack_from("BB", data, 4)
    total = struct.unpack_from("I", data, 6)[0]
    img_type = data[10 + 128 * 4]
    offset = 10 + 128 * 4 + 1 + 256 + 245
    normal = W > 0 and H > 0
    imgs, labels = [], []
    for _ in range(total):
        offset += 1                                   # start byte 0xff
        label = data[offset]; offset += 1
        if not normal:
            W, H = data[offset], data[offset + 1]; offset += 2
        offset += 2                                   # byte count
        img = np.zeros((H, W), np.float32)
        if img_type == 0:
            for y in range(H):
                white, x = True, 0
                while x < W:
                    n = data[offset]; offset += 1
                    if not white:
                        img[y, x:x + n] = 1.0
                    white, x = not white, x + n
        else:
            img = np.frombuffer(data, np.uint8, W * H, offset).reshape(W, H).T / 255.0
            offset += W * H
        imgs.append(img)
        labels.append(label)
    return imgs, np.array(labels, np.int32)


def crop(img):
    ys, xs = np.nonzero(img > 0.3)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else img


def fit(img, size):
    """Scale so the longest side is `size` (bilinear), keep aspect. Returns float image."""
    h, w = img.shape
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    return np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR), np.float32) / 255.0


def mnist_format(img):
    """MNIST preprocessing: fit into 20x20, paste into 28x28, shift so the center of mass is centered,
    as far as the digit stays inside the grid (np.roll would otherwise wrap ink to the far edge)."""
    a = fit(crop(img), 20)
    out = np.zeros((28, 28), np.float32)
    h, w = a.shape
    r0, c0 = (28 - h) // 2, (28 - w) // 2
    out[r0:r0 + h, c0:c0 + w] = a
    t = out.sum()
    if t > 0:
        ys, xs = np.mgrid[:28, :28]
        dy = min(max(round(13.5 - (ys * out).sum() / t), -r0), 28 - r0 - h)
        dx = min(max(round(13.5 - (xs * out).sum() / t), -c0), 28 - c0 - w)
        out = np.roll(out, (dy, dx), axis=(0, 1))
    return out


def thin(b):
    """Zhang-Suen thinning of a boolean image."""
    b = np.pad(b, 1).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = [np.roll(np.roll(b, -dy, 0), -dx, 1) for dy, dx in
                 [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]]   # P2..P9
            n = sum(P)
            trans = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)) for i in range(8))
            if step == 0:
                c = (P[0] * P[2] * P[4] == 0) & (P[2] * P[4] * P[6] == 0)
            else:
                c = (P[0] * P[2] * P[6] == 0) & (P[0] * P[4] * P[6] == 0)
            rm = (b == 1) & (n >= 2) & (n <= 6) & (trans == 1) & c
            if rm.any():
                b[rm] = 0
                changed = True
        if not changed:
            return b[1:-1, 1:-1].astype(bool)


def skeleton_segments(img):
    """Image -> (S, 4) segments joining 8-neighbouring skeleton pixels (pixel centers, y down)."""
    sk = thin(fit(crop(img), BOX) > 0.5)
    ys, xs = np.nonzero(sk)
    on = set(zip(ys.tolist(), xs.tolist()))
    segs = []
    for y, x in on:
        nb = [(y + dy, x + dx) for dy, dx in [(0, 1), (1, -1), (1, 0), (1, 1)] if (y + dy, x + dx) in on]
        segs.extend([x + 0.5, y + 0.5, nx + 0.5, ny + 0.5] for ny, nx in nb)
        if not nb and not any((y + dy, x + dx) in on for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx):
            segs.append([x + 0.5, y + 0.5, x + 0.5, y + 0.5])   # isolated pixel: a dot
    return np.array(segs, np.float32).reshape(-1, 4)


def pack(segs):
    seg = np.zeros((len(segs), MAX_SEG, 4), np.float32)
    mask = np.zeros((len(segs), MAX_SEG), bool)
    for i, s in enumerate(segs):
        s = s[:MAX_SEG]   # a few very long skeletons lose their tail; counted below
        seg[i, :len(s)] = s
        mask[i, :len(s)] = True
    return seg, mask


def build(train, test, out_path):
    (tr_imgs, tr_y), (te_imgs, te_y) = train, test
    n_val = len(tr_imgs) // 10
    with Pool(64) as pool:   # thinning is per image and slow in Python: use the box's cores
        out = {"img_train": np.stack(pool.map(mnist_format, tr_imgs[:-n_val], 256)), "img_y": tr_y[:-n_val],
               "img_test": np.stack(pool.map(mnist_format, te_imgs, 256)), "img_test_y": te_y}
        all_segs = {name: pool.map(skeleton_segments, imgs, 256) for name, imgs in
                    [("train", tr_imgs[:-n_val]), ("val", tr_imgs[-n_val:]), ("test", te_imgs)]}
    for name, y in [("train", tr_y[:-n_val]), ("val", tr_y[-n_val:]), ("test", te_y)]:
        segs = all_segs[name]
        print(f"  {name}: {len(segs)} drawings, segments median {int(np.median([len(s) for s in segs]))}, "
              f"over {MAX_SEG}: {sum(len(s) > MAX_SEG for s in segs)}", flush=True)
        out[f"st_{name}_seg"], out[f"st_{name}_mask"] = pack(segs)
        out[f"st_{name}_y"] = np.asarray(y, np.int32)
    np.savez_compressed(out_path, **out)
    print("wrote", out_path, {k: v.shape for k, v in out.items() if k.startswith("img")}, flush=True)


def main():
    d = Path(sys.argv[1])
    print("MADBase (Arabic)", flush=True)
    build(read_madbase(d / "madbase/train.parquet"), read_madbase(d / "madbase/test.parquet"), d / "arabic.npz")
    print("Hoda (Persian)", flush=True)
    build(read_hoda(d / "hoda/train.cdb"), read_hoda(d / "hoda/test.cdb"), d / "persian.npz")


if __name__ == "__main__":
    main()
