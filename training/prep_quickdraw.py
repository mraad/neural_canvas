"""Turn Quick, Draw! stroke files into padded segment arrays for Model 7 (runs on the GPU box).

    python prep_quickdraw.py DATA_DIR      # reads DATA_DIR/quickdraw/*.ndjson, writes DATA_DIR/quickdraw.npz

Uses the "simplified" files (strokes in a 0-255 box, CC BY 4.0). Only drawings the game recognized are
kept, and drawings with more than MAX_SEG segments are dropped. Per class, in a fixed random order:
30,000 for training, 3,000 for validation (picking runs), 3,000 for the final test.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strokes import strokes_to_segments  # noqa: E402

LABELS = ["apple", "eye", "cell phone", "hat", "face", "moon", "sun", "cup", "ice cream", "pencil", "ear", "book",
          "lollipop", "leaf", "t-shirt", "car", "palm tree", "tree", "line", "mountain"]   # order of model_7.js
SPLITS = {"train": 30000, "val": 3000, "test": 3000}
MAX_SEG = 128


def main():
    d = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    parts = {k: ([], []) for k in SPLITS}
    for y, name in enumerate(LABELS):
        segs = []
        with open(d / "quickdraw" / f"{name.replace(' ', '_')}.ndjson") as f:
            for line in f:
                r = json.loads(line)
                if not r["recognized"]:
                    continue
                s = strokes_to_segments([list(zip(xs, ys)) for xs, ys in r["drawing"]])
                if 0 < len(s) <= MAX_SEG:
                    segs.append(s)
        order = rng.permutation(len(segs))
        start = 0
        for k, n in SPLITS.items():
            for i in order[start:start + n]:
                parts[k][0].append(segs[i])
                parts[k][1].append(y)
            start += n
        print(f"{name:10s} {len(segs)} usable drawings", flush=True)

    out = {}
    for k, (segs, ys) in parts.items():
        seg = np.zeros((len(segs), MAX_SEG, 4), np.float32)
        mask = np.zeros((len(segs), MAX_SEG), bool)
        for i, s in enumerate(segs):
            seg[i, :len(s)] = s
            mask[i, :len(s)] = True
        out[f"qd_{k}_seg"], out[f"qd_{k}_mask"], out[f"qd_{k}_y"] = seg, mask, np.array(ys, np.int32)
        print(k, seg.shape)
    np.savez_compressed(d / "quickdraw.npz", **out)
    print("wrote", d / "quickdraw.npz")


if __name__ == "__main__":
    main()
