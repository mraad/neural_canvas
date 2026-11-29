"""Train Model 1 (MSE, 784-20-20-10) or Model 2 (cross-entropy, 784-40-40-10) on MNIST with NumPy only.

    python3 training/train_dense.py --model 1            # writes models/model_1/mnist_model_1.json
    python3 training/train_dense.py --model 2 --dry-run  # train and report, write nothing

Needs NumPy. Downloads mnist.npz (11 MB) into training/ on first run.

Each training image is randomly shifted by up to 2 pixels and sometimes made thicker or thinner.
Drawings on the board vary in exactly these ways, and a fully connected network cannot learn
them from MNIST alone (it has no notion of "the same shape one pixel to the left").
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
CONFIG = {
    1: {"sizes": [784, 20, 20, 10], "loss": "mse"},
    2: {"sizes": [784, 40, 40, 10], "loss": "ce"},
}


def load_mnist(path):
    if not path.exists():
        print(f"downloading {MNIST_URL}")
        urllib.request.urlretrieve(MNIST_URL, path)
    d = np.load(path)
    return d["x_train"] / 255.0, d["y_train"], d["x_test"] / 255.0, d["y_test"]


def neighbors(x):
    """The 3x3 neighborhood of every pixel, for a batch (N, 28, 28) -> (9, N, 28, 28)."""
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    return np.stack([p[:, i:i + 28, j:j + 28] for i in range(3) for j in range(3)])


def augment(x, rng):
    """Random shift of up to 2 px; 20% of images thicker (dilate), 10% thinner (erode)."""
    out = np.empty_like(x)
    dy, dx = rng.integers(-2, 3, len(x)), rng.integers(-2, 3, len(x))
    for i in range(len(x)):
        out[i] = np.roll(x[i], (dy[i], dx[i]), axis=(0, 1))
    r = rng.random(len(x))
    nb = neighbors(out)
    out[r < 0.2] = nb.max(0)[r < 0.2]
    thin = (r >= 0.2) & (r < 0.3)
    out[thin] = nb.min(0)[thin]
    return out


def forward(params, a):
    acts = [a]
    for i, (w, b) in enumerate(params):
        z = w @ acts[-1] + b
        acts.append(np.maximum(z, 0) if i < len(params) - 1 else z)
    return acts


def train(cfg, x, y, epochs, batch, lr, seed):
    rng = np.random.default_rng(seed)
    sizes = cfg["sizes"]
    params = [(rng.normal(0, np.sqrt(2 / a), (b, a)), np.zeros((b, 1))) for a, b in zip(sizes, sizes[1:])]
    m = [[np.zeros_like(p) for p in wb] for wb in params]
    v = [[np.zeros_like(p) for p in wb] for wb in params]
    step = 0
    for epoch in range(epochs):
        t0 = time.time()
        idx = rng.permutation(len(x))
        for s in range(0, len(idx), batch):
            j = idx[s:s + batch]
            acts = forward(params, augment(x[j], rng).reshape(len(j), 784).T)
            out, onehot = acts[-1], np.eye(10)[y[j]].T
            if cfg["loss"] == "ce":  # softmax + cross-entropy
                e = np.exp(out - out.max(0))
                g = e / e.sum(0) - onehot
            else:  # mean squared error on the raw output scores
                g = 2 * (out - onehot) / 10
            g /= len(j)
            step += 1
            for i in range(len(params) - 1, -1, -1):  # backprop + Adam
                w, b = params[i]
                grads = (g @ acts[i].T, g.sum(1, keepdims=True))
                if i:
                    g = (w.T @ g) * (acts[i] > 0)
                new = []
                for k, (p, gr) in enumerate(zip((w, b), grads)):
                    m[i][k] = 0.9 * m[i][k] + 0.1 * gr
                    v[i][k] = 0.999 * v[i][k] + 0.001 * gr * gr
                    mh, vh = m[i][k] / (1 - 0.9 ** step), v[i][k] / (1 - 0.999 ** step)
                    new.append(p - lr * mh / (np.sqrt(vh) + 1e-8))
                params[i] = tuple(new)
        print(f"epoch {epoch + 1:2d}/{epochs}  {time.time() - t0:4.1f}s")
    return params


def accuracy(params, x, y):
    return (forward(params, x.reshape(len(x), 784).T)[-1].argmax(0) == y).mean() * 100


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=int, choices=[1, 2], required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, default=ROOT / "training/mnist.npz")
    ap.add_argument("--out", type=Path, help="JSON path (default: models/model_N/mnist_model_N.json)")
    ap.add_argument("--dry-run", action="store_true", help="train and report, do not write the JSON")
    a = ap.parse_args()

    xtr, ytr, xte, yte = load_mnist(a.data)
    cfg = CONFIG[a.model]
    params = train(cfg, xtr, ytr, a.epochs, a.batch, a.lr, a.seed)

    rng = np.random.default_rng(1)
    print(f"test accuracy:           {accuracy(params, xte, yte):.1f}%")
    print(f"test, shifted/thickened: {accuracy(params, augment(xte, rng), yte):.1f}%")
    print(f"parameters: {sum(w.size + b.size for w, b in params):,}")

    if not a.dry_run:
        out = {}
        for n, (w, b) in enumerate(params, 1):
            out[f"L{n}"] = [[float(f"{v:.7g}") for v in row] for row in w]
            out[f"b{n}"] = [[float(f"{v:.7g}")] for v in b[:, 0]]
        path = a.out or ROOT / f"models/model_{a.model}/mnist_model_{a.model}.json"
        path.write_text(json.dumps(out, separators=(",", ":")))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
