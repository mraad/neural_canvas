"""Train a teacher or a browser model (1, 2, 6 or 7) with JAX: digits on MNIST images plus rendered pen
strokes, or Model 7 on Quick, Draw! strokes (--task quickdraw, see prep_quickdraw.py).

    python train_jax.py --role teacher --out runs/teacher.npz
    python train_jax.py --role student --model 2 --teacher runs/teacher.npz --seed 0 --out runs/m2_s0

Runs on one GPU (pick it with CUDA_VISIBLE_DEVICES). Needs DATA/mnist.npz and DATA/strokes.npz
(from prep_data.py). A student run writes OUT.json in the browser's weight format and OUT.metrics.json.

Each batch mixes MNIST images and de Jong pen strokes (--stroke-frac sets the share of strokes):
  images:  random affine (rotation, shear, scale, shift) plus elastic distortion (Simard et al. 2003)
  strokes: random affine on the pen points, then the board's own rasterizer (strokes.segments_to_input),
           so they look exactly like what drawingboard.js sends the model.
Students learn from the labels and from the teacher's softened outputs (Hinton et al. 2015).
Model 1 keeps its MSE loss: it regresses a mix of the one-hot label and the teacher's probabilities.
Softmax students get a temperature fitted on the pendigits validation writers, folded into the last layer.
"""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

from strokes import segments_to_input

# ---------- data ----------


def load_images(data, task):
    """Models 3/4: arrays from prep_images.py (img_* images, st_* skeleton strokes)."""
    z = np.load(data / f"{task}.npz")
    return {k: z[k] for k in z.files}


def load_quickdraw(data):
    q = np.load(data / "quickdraw.npz")
    return {k: q[k] for k in q.files}


def load(data):
    mn = np.load(data / "mnist.npz")
    st = np.load(data / "strokes.npz")
    d = {k: st[k] for k in st.files}
    d["img_train"], d["img_y"] = mn["x_train"][:54000] / 255.0, mn["y_train"][:54000]
    d["img_test"], d["img_test_y"] = mn["x_test"] / 255.0, mn["y_test"]
    return d


def gaussian_kernel(sigma, radius):
    x = jnp.arange(-radius, radius + 1)
    k = jnp.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def augment_images(key, x, elastic=34.0, thickness=True):
    """x: (B, 28, 28). Random affine plus elastic distortion (strength `elastic`, 0 = off), bilinear
    resampling; with `thickness`, 20% of images get thicker strokes and 10% thinner (3x3 max / min)."""
    B = x.shape[0]
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    rot = jax.random.uniform(k1, (B,), minval=-0.21, maxval=0.21)          # +-12 degrees
    shear = jax.random.uniform(k2, (B,), minval=-0.25, maxval=0.25)
    scale = jax.random.uniform(k3, (B, 2), minval=0.85, maxval=1.15)
    shift = jax.random.uniform(k4, (B, 2), minval=-2.0, maxval=2.0)
    field = jax.random.uniform(k5, (B, 2, 28, 28), minval=-1, maxval=1)
    g = gaussian_kernel(4.0, 8)
    field = jax.vmap(jax.vmap(lambda f: jax.scipy.signal.convolve2d(f, g[:, None] * g[None, :], mode="same")))(field) * elastic
    yy, xx = jnp.mgrid[:28, :28] - 13.5

    def one(img, r, sh, sc, t, f):
        c, s = jnp.cos(r), jnp.sin(r)
        A = jnp.array([[c, -s], [s, c]]) @ jnp.array([[1, sh], [0, 1]]) @ jnp.diag(1 / sc)
        src_x = A[0, 0] * xx + A[0, 1] * yy + 13.5 - t[0] + f[0]
        src_y = A[1, 0] * xx + A[1, 1] * yy + 13.5 - t[1] + f[1]
        return map_coordinates(img, [src_y, src_x], order=1, mode="constant", cval=0.0)

    out = jax.vmap(one)(x, rot, shear, scale, shift, field)
    if thickness:
        win = lambda op, init: jax.lax.reduce_window(out, init, op, (1, 3, 3), (1, 1, 1), "SAME")  # noqa: E731
        r = jax.random.uniform(k6, (B, 1, 1))
        out = jnp.where(r < 0.2, win(jax.lax.max, -jnp.inf), jnp.where(r < 0.3, win(jax.lax.min, jnp.inf), out))
    return out


def augment_segments(key, seg):
    """seg: (B, S, 4). Random rotation, shear and aspect change of the pen points (translation and
    overall size do not matter: the rasterizer re-fits every drawing)."""
    B = seg.shape[0]
    k1, k2, k3 = jax.random.split(key, 3)
    rot = jax.random.uniform(k1, (B,), minval=-0.21, maxval=0.21)
    shear = jax.random.uniform(k2, (B,), minval=-0.3, maxval=0.3)
    aspect = jnp.exp(jax.random.uniform(k3, (B,), minval=-0.25, maxval=0.25))
    c, s = jnp.cos(rot), jnp.sin(rot)
    a, b = c * aspect, -s + c * shear * aspect
    cc, d = s * aspect, c + s * shear * aspect
    x0, y0, x1, y1 = seg[..., 0], seg[..., 1], seg[..., 2], seg[..., 3]
    A = lambda x, y: (a[:, None] * x + b[:, None] * y, cc[:, None] * x + d[:, None] * y)  # noqa: E731
    nx0, ny0 = A(x0, y0)
    nx1, ny1 = A(x1, y1)
    return jnp.stack([nx0, ny0, nx1, ny1], -1)


# ---------- models ----------


def he(key, shape, fan_in):
    return jax.random.normal(key, shape) * jnp.sqrt(2.0 / fan_in)


def conv(x, w, b):
    return jax.lax.conv_general_dilated(x, w, (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")) + b


def pool(x):
    return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")


def init(key, arch):
    ks = iter(jax.random.split(key, 16))
    if arch in ("m1", "m2", "m3", "m5"):
        sizes = {"m1": [784, 20, 20, 10], "m2": [784, 40, 40, 10], "m3": [784, 20, 20, 15, 10],
                 "m5": [784, 40, 40, 40, 32]}[arch]
        return [{"w": he(next(ks), (a, b), a), "b": jnp.zeros(b)} for a, b in zip(sizes, sizes[1:])]
    if arch == "m7":
        return [{"w": he(next(ks), (3, 3, 1, 16), 9), "b": jnp.zeros(16)},
                {"w": he(next(ks), (3, 3, 16, 32), 144), "b": jnp.zeros(32)},
                {"w": he(next(ks), (800, 60), 800), "b": jnp.zeros(60)},
                {"w": he(next(ks), (60, 40), 60), "b": jnp.zeros(40)},
                {"w": he(next(ks), (40, 20), 40), "b": jnp.zeros(20)}]
    if arch == "m6":
        return [{"w": he(next(ks), (3, 3, 1, 8), 9), "b": jnp.zeros(8)},
                {"w": he(next(ks), (1352, 40), 1352), "b": jnp.zeros(40)},
                {"w": he(next(ks), (40, 40), 40), "b": jnp.zeros(40)},
                {"w": he(next(ks), (40, 10), 40), "b": jnp.zeros(10)}]
    # teacher: a larger CNN, never shipped to the browser
    return [{"w": he(next(ks), (3, 3, 1, 64), 9), "b": jnp.zeros(64)},
            {"w": he(next(ks), (3, 3, 64, 64), 576), "b": jnp.zeros(64)},
            {"w": he(next(ks), (3, 3, 64, 128), 576), "b": jnp.zeros(128)},
            {"w": he(next(ks), (3, 3, 128, 128), 1152), "b": jnp.zeros(128)},
            {"w": he(next(ks), (2048, 512), 2048), "b": jnp.zeros(512)},
            {"w": he(next(ks), (512, 10), 512), "b": jnp.zeros(10)}]


def apply(params, x, arch, key=None):
    """x: (B, 28, 28) in [0, 1]. Returns logits (B, classes) (raw scores for m1)."""
    B = x.shape[0]
    if arch == "m7":
        a = pool(jax.nn.relu(conv(x[..., None], params[0]["w"], params[0]["b"])))   # 26 -> 13
        a = pool(jax.nn.relu(conv(a, params[1]["w"], params[1]["b"])))              # 11 -> 5
        a = jax.nn.relu(a.reshape(B, -1) @ params[2]["w"] + params[2]["b"])         # height, width, channel
        a = jax.nn.relu(a @ params[3]["w"] + params[3]["b"])
        return a @ params[4]["w"] + params[4]["b"]
    if arch in ("m1", "m2", "m3", "m5"):   # m5 returns its raw 32-D embedding
        a = x.reshape(B, 784)
        for i, p in enumerate(params):
            a = a @ p["w"] + p["b"]
            a = jax.nn.relu(a) if i < len(params) - 1 else a
        return a
    if arch == "m6":
        a = pool(jax.nn.relu(conv(x[..., None], params[0]["w"], params[0]["b"])))
        a = a.reshape(B, -1)                       # height, width, channel order, as model_6.js
        a = jax.nn.relu(a @ params[1]["w"] + params[1]["b"])
        a = jax.nn.relu(a @ params[2]["w"] + params[2]["b"])
        return a @ params[3]["w"] + params[3]["b"]
    a = x[..., None]
    a = jax.nn.relu(conv(a, params[0]["w"], params[0]["b"]))
    a = pool(jax.nn.relu(conv(a, params[1]["w"], params[1]["b"])))   # 24 -> 12
    a = jax.nn.relu(conv(a, params[2]["w"], params[2]["b"]))
    a = pool(jax.nn.relu(conv(a, params[3]["w"], params[3]["b"])))   # 8 -> 4
    a = jax.nn.relu(a.reshape(B, -1) @ params[4]["w"] + params[4]["b"])
    if key is not None:                                                # dropout 0.5 while training
        a = a * jax.random.bernoulli(key, 0.5, a.shape) * 2.0
    return a @ params[5]["w"] + params[5]["b"]


# ---------- training ----------


def adam_init(params):
    z = jax.tree.map(jnp.zeros_like, params)
    return {"m": z, "v": z, "t": 0}


MARGIN = 1.0   # Model 5: different digits are pushed at least this far apart (unit-length embeddings, max 2)


def pair_metrics(emb, y, seed=0, n=20000):
    """Balanced same/different-digit pairs: ROC AUC of -distance, and distances for thresholding."""
    rng = np.random.default_rng(seed)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    a = rng.integers(0, len(y), n)
    b = np.empty(n, int)
    for i in range(n):   # first half same digit, second half different digit
        pool_ = np.flatnonzero(y == y[a[i]]) if i < n // 2 else np.flatnonzero(y != y[a[i]])
        b[i] = rng.choice(pool_)
    d = np.linalg.norm(e[a] - e[b], axis=1)
    same = np.arange(n) < n // 2
    ranks = d.argsort().argsort()   # AUC = P(distance of a same pair < distance of a different pair)
    auc = 1 - (ranks[same].sum() - same.sum() * (same.sum() - 1) / 2) / (same.sum() * (~same).sum())
    return float(auc), d, same


def make_step(arch, teacher, kd, T, lr_fn):
    def loss_fn(params, x, y, key):
        out = apply(params, x, arch, key if arch == "teacher" else None)
        if arch == "m5":   # contrastive loss on unit-length embeddings, over all pairs in the batch
            e = out / (jnp.linalg.norm(out, axis=-1, keepdims=True) + 1e-8)
            d = jnp.sqrt(jnp.maximum(((e[:, None, :] - e[None, :, :]) ** 2).sum(-1), 1e-12))
            same = (y[:, None] == y[None, :]).astype(jnp.float32)
            off = 1.0 - jnp.eye(len(y))
            pos = (same * off * d ** 2).sum() / jnp.maximum((same * off).sum(), 1)
            neg = ((1 - same) * jax.nn.relu(MARGIN - d) ** 2).sum() / jnp.maximum((1 - same).sum(), 1)
            return pos + neg
        onehot = jax.nn.one_hot(y, out.shape[-1])
        if teacher is None:
            soft = None
        else:
            soft = jax.nn.softmax(apply(teacher, x, "teacher") / T)
        if arch == "m1":                                                # MSE, as Model 1 always was
            target = onehot if soft is None else (1 - kd) * onehot + kd * soft
            return jnp.mean(jnp.sum((out - target) ** 2, -1))
        ce = -jnp.mean(jnp.sum(onehot * jax.nn.log_softmax(out), -1))
        if soft is None:
            return ce
        kl = jnp.mean(jnp.sum(soft * (jnp.log(soft + 1e-12) - jax.nn.log_softmax(out / T)), -1))
        return (1 - kd) * ce + kd * T * T * kl

    @jax.jit
    def step(params, opt, x, y, key):
        loss, g = jax.value_and_grad(loss_fn)(params, x, y, key)
        t = opt["t"] + 1
        lr = lr_fn(t)
        m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, opt["m"], g)
        v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, opt["v"], g)
        params = jax.tree.map(lambda p, m, v: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8), params, m, v)
        return params, {"m": m, "v": v, "t": t}, loss

    return step


def render(d, name, idx=None):
    seg, mask = d[f"{name}_seg"], d[f"{name}_mask"]
    if idx is not None:
        seg, mask = seg[idx], mask[idx]
    out = []
    for i in range(0, len(seg), 2048):
        out.append(np.asarray(segments_to_input(jnp.asarray(seg[i:i + 2048]), jnp.asarray(mask[i:i + 2048]))))
    return np.concatenate(out)


def evaluate(params, arch, sets):
    f = jax.jit(lambda x: apply(params, x, arch))
    res = {}
    for name, (x, y) in sets.items():
        logits = np.concatenate([np.asarray(f(jnp.asarray(x[i:i + 4096]))) for i in range(0, len(x), 4096)])
        res[name] = {"acc": float((logits.argmax(1) == y).mean() * 100), "logits": logits}
    return res


def fit_temperature(logits, y):
    """Temperature that minimizes validation negative log-likelihood (Guo et al. 2017)."""
    best = (1e9, 1.0)
    for T in np.exp(np.linspace(np.log(0.25), np.log(8), 200)):
        z = logits / T
        z = z - z.max(1, keepdims=True)
        nll = -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()
        best = min(best, (nll, float(T)))
    return best[1]


def export(params, arch, T, path):
    """Write the browser's JSON format (README "Model Weight Format"). Dense weights are (out, in)."""
    p = jax.tree.map(lambda a: np.asarray(a, np.float64), params)
    r = lambda a: [[float(f"{v:.7g}") for v in row] for row in a]  # noqa: E731
    col = lambda b: [[float(f"{v:.7g}")] for v in b]  # noqa: E731
    out = {}
    if arch == "m7":   # JSON numbers the dense layers L3..L5 after the two conv layers
        k4 = lambda a: [[[[float(f"{v:.7g}") for v in c] for c in kw] for kw in kh] for kh in a]  # noqa: E731
        out["K1"], out["b1"] = k4(p[0]["w"]), [float(f"{v:.7g}") for v in p[0]["b"]]
        out["K2"], out["b2"] = k4(p[1]["w"]), [float(f"{v:.7g}") for v in p[1]["b"]]
        for n, layer in zip((3, 4, 5), p[2:]):
            w, b = layer["w"].T, layer["b"]
            if n == 5:
                w, b = w / T, b / T
            out[f"L{n}"], out[f"b{n}"] = r(w), col(b)
    elif arch in ("m1", "m2", "m3", "m5"):
        for n, layer in enumerate(p, 1):
            w, b = layer["w"].T, layer["b"]
            if n == len(p) and arch != "m5":
                w, b = w / T, b / T
            out[f"L{n}"], out[f"b{n}"] = r(w), col(b)
    else:
        out["K1"] = [[[[float(f"{v:.7g}") for v in c] for c in kw] for kw in kh] for kh in p[0]["w"]]
        out["b1"] = [float(f"{v:.7g}") for v in p[0]["b"]]
        for n, layer in zip((2, 3, 4), p[1:]):
            w, b = layer["w"].T, layer["b"]
            if n == 4:
                w, b = w / T, b / T
            out[f"L{n}"], out[f"b{n}"] = r(w), col(b)
    Path(path).write_text(json.dumps(out, separators=(",", ":")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["teacher", "student"], required=True)
    ap.add_argument("--model", type=int, choices=[1, 2, 3, 5, 6, 7], help="3 is also used for Model 4 (--task persian)")
    ap.add_argument("--task", choices=["digits", "quickdraw", "arabic", "persian"], default="digits")
    ap.add_argument("--flip", type=int, default=1, help="quickdraw: 1 = random horizontal flips of the strokes")
    ap.add_argument("--teacher", type=Path, help="teacher .npz; omit for a no-distillation baseline")
    ap.add_argument("--kd", type=float, default=0.7, help="weight of the teacher's soft targets")
    ap.add_argument("--T", type=float, default=4.0, help="distillation temperature")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--stroke-frac", type=float, default=0.5, help="share of each batch that is rendered pen strokes")
    ap.add_argument("--elastic", type=float, default=34.0, help="elastic distortion strength for MNIST images (0 = off)")
    ap.add_argument("--thickness", type=int, default=1, help="1 = also make some MNIST images thicker or thinner")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, default=Path.home() / "neural_canvas_train/data")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    arch = "teacher" if a.role == "teacher" else f"m{a.model}"
    qd = a.task == "quickdraw"
    image_task = a.task in ("arabic", "persian")   # Models 3 and 4: images plus skeleton strokes
    assert qd == (arch == "m7") and image_task == (arch == "m3"), "model / task mismatch"
    d = load_quickdraw(a.data) if qd else load_images(a.data, a.task) if image_task else load(a.data)
    st = "st" if image_task else "dj"
    print(f"{arch}: devices {jax.devices()}", flush=True)

    teacher = None
    if a.teacher:
        tz = np.load(a.teacher)
        teacher = [{"w": jnp.asarray(tz[f"w{i}"]), "b": jnp.asarray(tz[f"b{i}"])} for i in range(len(tz.files) // 2)]

    key = jax.random.PRNGKey(a.seed)
    key, k = jax.random.split(key)
    params = init(k, arch)
    opt = adam_init(params)
    lr_fn = lambda t: a.lr * 0.5 * (1 + jnp.cos(jnp.pi * jnp.minimum(t / a.steps, 1.0)))  # noqa: E731
    step = make_step(arch, teacher, a.kd, a.T, lr_fn)

    if qd:
        seg, mask, seg_y = jnp.asarray(d["qd_train_seg"]), jnp.asarray(d["qd_train_mask"]), jnp.asarray(d["qd_train_y"])

        @jax.jit
        def make_batch(key):
            k1, k2, k3 = jax.random.split(key, 3)
            j = jax.random.randint(k1, (a.batch,), 0, seg.shape[0])
            sg = augment_segments(k2, seg[j])
            if a.flip:   # mirror x of both segment ends for half the drawings
                f = jnp.where(jax.random.bernoulli(k3, 0.5, (a.batch, 1)), -1.0, 1.0)
                sg = sg * jnp.stack([f, jnp.ones_like(f), f, jnp.ones_like(f)], -1)
            return segments_to_input(sg, mask[j]), seg_y[j]
    else:
        img, img_y = jnp.asarray(d["img_train"], jnp.float32), jnp.asarray(d["img_y"])
        seg, mask, seg_y = jnp.asarray(d[f"{st}_train_seg"]), jnp.asarray(d[f"{st}_train_mask"]), jnp.asarray(d[f"{st}_train_y"])
        n_st = int(round(a.batch * a.stroke_frac)); n_img = a.batch - n_st

        @jax.jit
        def make_batch(key):
            k1, k2, k3, k4 = jax.random.split(key, 4)
            i = jax.random.randint(k1, (n_img,), 0, img.shape[0])
            j = jax.random.randint(k2, (n_st,), 0, seg.shape[0])
            xi = augment_images(k3, img[i], a.elastic, bool(a.thickness))
            xs = segments_to_input(augment_segments(k4, seg[j]), mask[j])
            return jnp.concatenate([xi, xs]), jnp.concatenate([img_y[i], seg_y[j]])

    t0 = time.time()
    for s in range(1, a.steps + 1):
        key, kb, kd_ = jax.random.split(key, 3)
        x, y = make_batch(kb)
        params, opt, loss = step(params, opt, x, y, kd_)
        if s % 2000 == 0 or s == a.steps:
            print(f"step {s}/{a.steps} loss {float(loss):.4f} {time.time() - t0:.0f}s", flush=True)

    if image_task:
        sets = {"image_test": (d["img_test"], d["img_test_y"]), "strokes_val": (render(d, "st_val"), d["st_val_y"]),
                "strokes_test": (render(d, "st_test"), d["st_test_y"])}
    elif qd:
        sets = {"qd_val": (render(d, "qd_val"), d["qd_val_y"]), "qd_test": (render(d, "qd_test"), d["qd_test_y"])}
    else:
        sets = {
            "mnist_test": (d["img_test"], d["img_test_y"]),
            "strokes_val": (render(d, "dj_val"), d["dj_val_y"]),
            "strokes_test": (render(d, "dj_test"), d["dj_test_y"]),
            "pen_val": (render(d, "pen_val"), d["pen_val_y"]),
            "pen_test": (render(d, "pen_test"), d["pen_test_y"]),
        }
    res = evaluate(params, arch, sets)
    if arch == "m5":   # accuracy at the threshold that is best on validation pairs, AUC on every set
        _, dv, sv = pair_metrics(res["pen_val"]["logits"], sets["pen_val"][1])
        thr = max(np.unique(np.round(dv, 3)), key=lambda t: ((dv < t) == sv).mean())
        metrics = {}
        for k in res:
            auc, dk, sk = pair_metrics(res[k]["logits"], sets[k][1], seed=1)
            metrics[f"{k}_auc"] = round(auc * 100, 2)
            metrics[f"{k}_pairacc"] = round(float(((dk < thr) == sk).mean() * 100), 2)
        metrics.update(arch=arch, task=a.task, seed=a.seed, stroke_frac=a.stroke_frac, elastic=a.elastic,
                       thickness=a.thickness, threshold=round(float(thr), 3), margin=MARGIN, steps=a.steps,
                       seconds=round(time.time() - t0))
        print(json.dumps(metrics), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        export(params, arch, 1.0, str(a.out) + ".json")
        Path(str(a.out) + ".metrics.json").write_text(json.dumps(metrics))
        return
    T = 1.0
    if arch in ("m2", "m3", "m6", "m7"):
        vkey = "qd_val" if qd else "strokes_val" if image_task else "pen_val"
        T = fit_temperature(res[vkey]["logits"], sets[vkey][1])
    metrics = {k: round(v["acc"], 2) for k, v in res.items()}
    metrics.update(arch=arch, task=a.task, flip=a.flip, seed=a.seed, stroke_frac=a.stroke_frac, elastic=a.elastic, thickness=a.thickness, kd=a.kd if teacher is not None else 0.0, T_distill=a.T, temperature=round(T, 3),
                   steps=a.steps, seconds=round(time.time() - t0))
    print(json.dumps(metrics), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    if arch == "teacher":
        np.savez(a.out, **{f"{k}{i}": np.asarray(p[k]) for i, p in enumerate(params) for k in ("w", "b")})
        Path(str(a.out) + ".metrics.json").write_text(json.dumps(metrics))
    else:
        export(params, arch, T, str(a.out) + ".json")
        Path(str(a.out) + ".metrics.json").write_text(json.dumps(metrics))


if __name__ == "__main__":
    main()
