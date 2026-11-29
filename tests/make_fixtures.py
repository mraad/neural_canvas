"""Write tests/fixtures.json: test inputs and the outputs a NumPy forward pass gives for each model.

The forward passes follow the weight format in README.md ("Model Weight Format"), written
independently of the JavaScript, so tests/forward.test.mjs catches index-order mistakes in
the browser code. Rerun after changing any weights:  python3 tests/make_fixtures.py
"""

import json
from pathlib import Path

import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
from strokes import strokes_to_input  # noqa: E402


def load(n):
    m = json.loads((ROOT / f"models/model_{n}/mnist_model_{n}.json").read_text())
    return {k: np.asarray(v, dtype=np.float64) for k, v in m.items()}


def relu(z):
    return np.maximum(z, 0)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def dense(m, a, layers):
    """Layers Ln, bn for n in layers; ReLU on all but the last. a: (k, 1) column."""
    for i, n in enumerate(layers):
        a = m[f"L{n}"] @ a + m[f"b{n}"].reshape(-1, 1)
        if i < len(layers) - 1:
            a = relu(a)
    return a


def conv(x, k, b):
    """VALID conv, stride 1. x: (H, W, Cin), k: (kh, kw, Cin, F) -> (H-kh+1, W-kw+1, F)."""
    win = sliding_window_view(x, k.shape[:2], axis=(0, 1))  # (H', W', Cin, kh, kw)
    return np.einsum("ijcab,abcf->ijf", win, k) + b.reshape(-1)


def pool(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w]
    return a.reshape(h // 2, 2, w // 2, 2, -1).max(axis=(1, 3))


def cnn(m, img, convs, layers):
    a = img.reshape(28, 28, 1)
    for n in convs:
        a = pool(relu(conv(a, m[f"K{n}"], m[f"b{n}"])))
    return softmax(dense(m, a.reshape(-1, 1), layers))  # height, width, channel order


def inputs():
    yy, xx = np.mgrid[:28, :28]
    seven = np.zeros((28, 28))
    seven[5:8, 6:22] = 1
    for r in range(8, 25):
        c = int(21 - (r - 8) * 0.55)
        seven[r, c:c + 3] = 1
    one = np.clip(1.5 - np.abs(xx - 14), 0, 1) * ((yy >= 4) & (yy <= 23))
    ring = np.clip(1.5 - np.abs(np.hypot(yy - 14, xx - 14) - 7.5), 0, 1)
    return [seven.ravel(), one.ravel(), ring.ravel()]


def stroke_cases():
    """Drawings in board coordinates (internal 280-px buffer), covering the rasterizer's branches."""
    t = np.linspace(0, 2 * np.pi, 25)
    ring = [(140 + 60 * np.cos(a), 140 + 90 * np.sin(a)) for a in t]
    return [
        [[(60, 40), (220, 40), (110, 250)]],                            # a 7: one stroke
        [[(140, 30), (140, 250)]],                                       # a 1: zero width, so height sets the scale
        [ring],                                                          # a 0
        [[(80, 60), (80, 160), (200, 160)], [(170, 40), (170, 260)]],   # a 4: two strokes
        [[(100, 100), (180, 120)], [(150, 200)]],                        # a stroke plus a one-point stroke
        [[(150, 150)]],                                                  # a single dot: zero span
    ]


def main():
    xs = inputs()
    col = [x.reshape(784, 1) for x in xs]
    m = {n: load(n) for n in range(1, 8)}
    exp = {
        "1": [dense(m[1], x, [1, 2, 3]).ravel() for x in col],  # raw scores (MSE model)
        "2": [softmax(dense(m[2], x, [1, 2, 3])).ravel() for x in col],
        "3": [softmax(dense(m[3], x, [1, 2, 3, 4])).ravel() for x in col],
        "4": [softmax(dense(m[4], x, [1, 2, 3, 4])).ravel() for x in col],
        "6": [cnn(m[6], x, [1], [2, 3, 4]).ravel() for x in xs],
        "7": [cnn(m[7], x, [1, 2], [3, 4, 5]).ravel() for x in xs],
    }
    pairs = [(0, 1), (1, 2), (0, 0)]
    emb = [dense(m[5], x, [1, 2, 3, 4]).ravel() for x in col]
    emb = [e / np.linalg.norm(e) for e in emb]   # Model 5 compares unit-length embeddings
    exp["5"] = [{"pair": p, "dist": float(np.linalg.norm(emb[p[0]] - emb[p[1]]))} for p in pairs]

    strokes = stroke_cases()
    out = {
        "strokes": [{"strokes": [[{"x": float(x), "y": float(y)} for x, y in st] for st in d],
                     "expected": strokes_to_input(d).ravel().tolist()} for d in strokes],
        "inputs": [x.tolist() for x in xs],
        "expected": {k: [v if isinstance(v, dict) else v.tolist() for v in vs] for k, vs in exp.items()},
    }
    (ROOT / "tests/fixtures.json").write_text(json.dumps(out))
    for k in ("1", "2", "3", "4", "6", "7"):
        print(f"model {k}: argmax per input = {[int(np.argmax(v)) for v in exp[k]]}")
    print("model 5: distances =", [round(e["dist"], 4) for e in exp["5"]])


if __name__ == "__main__":
    main()
