"""Summarize training runs and check each exported browser model independently.

    python summarize.py RUNS_DIR [MODELS_DIR]

Runs are ranked per model by pen_val (real pen digits from 30 writers). For every exported JSON,
the pen_test accuracy (14 other writers) is recomputed with the NumPy forward pass from
tests/make_fixtures.py, which tests/forward.test.mjs checks against the browser code. If the two
numbers agree, the JSON is what was trained. With MODELS_DIR (the repo's models/), the currently
shipped Models 1, 2 and 6 are scored on the same sets.
"""

import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tests"))
from make_fixtures import cnn, dense, softmax  # noqa: E402
from strokes import segments_to_input  # noqa: E402
from train_jax import pair_metrics  # noqa: E402

COLS = ["mnist_test", "strokes_val", "strokes_test", "pen_val", "pen_test"]


def numpy_forward(arch, m, X):
    if arch == "m1":
        return np.stack([dense(m, x.reshape(784, 1), [1, 2, 3]).ravel() for x in X])
    if arch == "m2":
        return np.stack([softmax(dense(m, x.reshape(784, 1), [1, 2, 3])).ravel() for x in X])
    if arch == "m3":
        return np.stack([softmax(dense(m, x.reshape(784, 1), [1, 2, 3, 4])).ravel() for x in X])
    if arch == "m7":
        return np.stack([cnn(m, x, [1, 2], [3, 4, 5]).ravel() for x in X])
    return np.stack([cnn(m, x, [1], [2, 3, 4]).ravel() for x in X])


def load_json(path):
    return {k: np.asarray(v, np.float64) for k, v in json.loads(Path(path).read_text()).items()}


def main():
    runs = Path(sys.argv[1])
    data = Path.home() / "neural_canvas_train/data"
    st = np.load(data / "strokes.npz")

    def rendered(name):
        x = np.concatenate([np.asarray(segments_to_input(jnp.asarray(st[f"{name}_seg"][i:i + 2048]), jnp.asarray(st[f"{name}_mask"][i:i + 2048])))
                            for i in range(0, len(st[f"{name}_y"]), 2048)])
        return x.astype(np.float64), st[f"{name}_y"]

    pen_test = rendered("pen_test")
    rows = []
    qd_rows = []
    if (data / "quickdraw.npz").exists() and any(runs.glob("m7*.metrics.json")):   # Model 7 runs plus shipped weights
        q = np.load(data / "quickdraw.npz")

        def qrendered(name):
            x = np.concatenate([np.asarray(segments_to_input(jnp.asarray(q[f"{name}_seg"][i:i + 2048]), jnp.asarray(q[f"{name}_mask"][i:i + 2048])))
                                for i in range(0, len(q[f"{name}_y"]), 2048)])
            return x.astype(np.float64), q[f"{name}_y"]

        qsets = {"qd_val": qrendered("qd_val"), "qd_test": qrendered("qd_test")}
        for mpath in sorted(runs.glob("m7*.metrics.json")):
            met = json.loads(mpath.read_text())
            m = load_json(str(mpath).replace(".metrics.json", ".json"))
            x, y = qsets["qd_test"]
            met["numpy_qd_test"] = float((numpy_forward("m7", m, x).argmax(1) == y).mean() * 100)
            met["name"] = mpath.name.replace(".metrics.json", "")
            qd_rows.append(met)
        if len(sys.argv) > 2:
            m = load_json(Path(sys.argv[2]) / "model_7/mnist_model_7.json")
            met = {k: float((numpy_forward("m7", m, x).argmax(1) == y).mean() * 100) for k, (x, y) in qsets.items()}
            qd_rows.append({**met, "name": "SHIPPED model 7"})

    img_rows = []   # Models 3 (Arabic) and 4 (Persian): image test, skeleton-stroke val/test
    for task, shipped in [("arabic", 3), ("persian", 4)]:
        if not (data / f"{task}.npz").exists():
            continue
        z = np.load(data / f"{task}.npz")

        def zrendered(name):
            x = np.concatenate([np.asarray(segments_to_input(jnp.asarray(z[f"{name}_seg"][i:i + 2048]), jnp.asarray(z[f"{name}_mask"][i:i + 2048])))
                                for i in range(0, len(z[f"{name}_y"]), 2048)])
            return x.astype(np.float64), z[f"{name}_y"]

        zsets = {"image_test": (z["img_test"].astype(np.float64), z["img_test_y"]),
                 "strokes_val": zrendered("st_val"), "strokes_test": zrendered("st_test")}
        for mpath in sorted(runs.glob(f"m3_{task}_*.metrics.json")):
            met = json.loads(mpath.read_text())
            m = load_json(str(mpath).replace(".metrics.json", ".json"))
            x, y = zsets["strokes_test"]
            met["numpy_strokes_test"] = float((numpy_forward("m3", m, x).argmax(1) == y).mean() * 100)
            met["name"] = mpath.name.replace(".metrics.json", "")
            img_rows.append(met)
        if len(sys.argv) > 2:
            m = load_json(Path(sys.argv[2]) / f"model_{shipped}/mnist_model_{shipped}.json")
            met = {k: float((numpy_forward("m3", m, x).argmax(1) == y).mean() * 100) for k, (x, y) in zsets.items()}
            img_rows.append({**met, "task": task, "name": f"SHIPPED model {shipped}"})

    m5_rows = []   # Model 5 (Siamese): pair metrics, not accuracy
    for mpath in sorted(runs.glob("m5*.metrics.json")):
        met = json.loads(mpath.read_text())
        m = load_json(str(mpath).replace(".metrics.json", ".json"))
        emb = np.stack([dense(m, x.reshape(784, 1), [1, 2, 3, 4]).ravel() for x in pen_test[0]])
        met["numpy_pen_test_auc"] = pair_metrics(emb, pen_test[1], seed=1)[0] * 100
        met["name"] = mpath.name.replace(".metrics.json", "")
        m5_rows.append(met)
    if len(sys.argv) > 2 and m5_rows:
        m = load_json(Path(sys.argv[2]) / "model_5/mnist_model_5.json")
        met = {"name": "SHIPPED model 5 (unit length)"}
        for key, (x, y) in {"pen_val": rendered("pen_val"), "pen_test": pen_test}.items():
            emb = np.stack([dense(m, xi.reshape(784, 1), [1, 2, 3, 4]).ravel() for xi in x])
            met[f"{key}_auc"] = pair_metrics(emb, y, seed=1)[0] * 100
        m5_rows.append(met)

    for mpath in sorted(runs.glob("*.metrics.json")):
        met = json.loads(mpath.read_text())
        if met.get("task") in ("quickdraw", "arabic", "persian") or met.get("arch") == "m5":
            continue
        if met["arch"] != "teacher":
            m = load_json(str(mpath).replace(".metrics.json", ".json"))
            met["numpy_pen_test"] = float((numpy_forward(met["arch"], m, pen_test[0]).argmax(1) == pen_test[1]).mean() * 100)
        met["name"] = mpath.name.replace(".metrics.json", "")
        rows.append(met)

    if len(sys.argv) > 2:
        mn = np.load(data / "mnist.npz")
        full = {"mnist_test": (mn["x_test"] / 255.0, mn["y_test"]), "strokes_val": rendered("dj_val"),
                "strokes_test": rendered("dj_test"), "pen_val": rendered("pen_val"), "pen_test": pen_test}
        for arch, n in [("m1", 1), ("m2", 2), ("m6", 6)]:
            m = load_json(Path(sys.argv[2]) / f"model_{n}/mnist_model_{n}.json")
            met: dict = {k: float((numpy_forward(arch, m, x).argmax(1) == y).mean() * 100) for k, (x, y) in full.items()}
            met.update(arch=arch, name=f"SHIPPED model {n}")
            rows.append(met)

    if qd_rows:
        qd_rows.sort(key=lambda r: -r["qd_val"])
        print(f"{'run (Quick, Draw!, 20 classes)':34s}{'qd_val':>9s}{'qd_test':>9s}   numpy qd_test")
        for r in qd_rows:
            chk = f"{r['numpy_qd_test']:10.2f}" if "numpy_qd_test" in r else ""
            print(f"{r['name']:34s}{r['qd_val']:9.2f}{r['qd_test']:9.2f}   {chk}")
        print()
    if img_rows:
        img_rows.sort(key=lambda r: (r["task"], -r["strokes_val"]))
        print(f"{'run (Models 3/4)':34s}{'image_test':>11s}{'strokes_val':>12s}{'strokes_test':>13s}   numpy strokes_test")
        for r in img_rows:
            chk = f"{r['numpy_strokes_test']:10.2f}" if "numpy_strokes_test" in r else ""
            print(f"{r['name']:34s}{r['image_test']:11.2f}{r['strokes_val']:12.2f}{r['strokes_test']:13.2f}   {chk}")
        print()
    if m5_rows:
        m5_rows.sort(key=lambda r: -r["pen_val_auc"])
        print(f"{'run (Model 5, pair AUC %)':34s}{'pen_val':>9s}{'pen_test':>9s}{'test acc':>9s}   numpy pen_test AUC")
        for r in m5_rows:
            acc = f"{r['pen_test_pairacc']:9.2f}" if "pen_test_pairacc" in r else " " * 9
            chk = f"{r['numpy_pen_test_auc']:10.2f}" if "numpy_pen_test_auc" in r else ""
            print(f"{r['name']:34s}{r['pen_val_auc']:9.2f}{r['pen_test_auc']:9.2f}{acc}   {chk}")
        print()
    rows = [r for r in rows if "pen_val" in r]
    if not rows:
        return
    rows.sort(key=lambda r: (r["arch"], -r["pen_val"]))
    print(f"{'run':26s}" + "".join(f"{c:>13s}" for c in COLS) + "   numpy pen_test")
    for r in rows:
        chk = f"{r['numpy_pen_test']:10.2f}" if "numpy_pen_test" in r else ""
        print(f"{r['name']:26s}" + "".join(f"{r[c]:13.2f}" for c in COLS) + "   " + chk)


if __name__ == "__main__":
    main()
