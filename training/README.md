# Training

The browser only runs the models. Training happens offline on a GPU machine with JAX, and the
weights come back as the JSON files in `models/`. The browser code does not change when weights do.

## Files

| File | What it does |
|---|---|
| `strokes.py` | Strokes to 28×28 input. Same math as `strokesToInput()` in `drawingboard/drawingboard.js` (checked by `tests/forward.test.mjs`). NumPy version for one drawing, JAX version for batches. |
| `prep_data.py` | Turns the downloaded stroke datasets into padded segment arrays (`strokes.npz`). |
| `train_jax.py` | Trains the teacher or one browser model (1, 2 or 6) on one GPU. |
| `summarize.py` | Table of all runs, plus an independent NumPy check of each exported JSON file. |
| `gpu_run.sh` | Runs one job on one GPU with the right CUDA libraries, and logs it. |

## Data

Each training batch mixes MNIST images and pen strokes (`--stroke-frac`, 0.5 in the shipped runs):

- **MNIST** images, with random affine distortions, optional elastic distortion (`--elastic`) and
  optional thicker/thinner strokes (`--thickness`).
- **MNIST stroke sequences** (de Jong 2016): the MNIST digits as pen paths. They are rendered with the
  board's own rasterizer, so they look exactly like what the board sends the model. Train images
  54,000–59,999 are held out and reported as `strokes_val`.
- **UCI pen-based digits**: 10,992 real tablet digits from 44 writers, never trained on. They are the
  closest thing here to digits drawn in the browser. The 30 writers of its `.tra` file (`pen_val`) pick
  the runs; the 14 writers of its `.tes` file (`pen_test`) are the final test.

Download into `~/neural_canvas_train/data` on the GPU machine:

```sh
curl -sSL -o mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
curl -sSL -o dejong.tar.gz https://github.com/edwin-de-jong/mnist-digits-stroke-sequence-data/raw/master/sequences.tar.gz
curl -sSL -o pendigits.zip "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"
mkdir -p dejong pendigits && tar xzf dejong.tar.gz -C dejong && (cd pendigits && python3 -m zipfile -e ../pendigits.zip .)
```

## Run

Layout on the GPU machine: `~/neural_canvas_train/{code,data,runs,logs,.venv}`, with this repo's
`training/`, `tests/` and `models/` folders copied into `code/`. The venv needs `jax[cuda13]` and `numpy`.
Run every job inside tmux; independent jobs go on different GPUs at the same time.

```sh
G=~/neural_canvas_train/code/training/gpu_run.sh; R=~/neural_canvas_train
tmux new-session -d -s prep "$G 0 prep prep_data.py $R/data"
tmux new-session -d -s train -n teacher "$G 0 teacher train_jax.py --role teacher --steps 60000 --out $R/runs/teacher.npz"
# one window per run, spread over GPUs 0-3 (the teacher is only needed for --teacher/--kd runs)
tmux new-window -t train -n m2 "$G 1 m2 train_jax.py --role student --model 2 --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0 --out $R/runs/m2"
tmux new-session -d -s sum "$G 0 summary summarize.py $R/runs $R/code/models"
```

Pick the run with the best `pen_val` for each model (real pen digits; never pick by a test set), copy its `.json` to
`models/model_N/mnist_model_N.json`, then run `python3 tests/make_fixtures.py && node tests/forward.test.mjs`.

## Shipped runs

Chosen by `pen_val` from the 60 runs of sweeps 2 and 3 (`results/sweeps.txt`; metrics of each shipped run in `results/`):

| Model | Command options | pen_val | pen_test | MNIST test |
|---|---|---|---|---|
| 1 | `--model 1 --stroke-frac 0.5 --elastic 34 --thickness 0 --seed 0` | 84.68 | 80.59 | 94.45 |
| 2 | `--model 2 --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0` | 93.26 | 91.05 | 98.46 |
| 6 | `--model 6 --stroke-frac 0.5 --elastic 0 --thickness 1 --seed 1` | 95.38 | 92.91 | 99.11 |

What did not help on real pen input: distillation from the teacher (`--teacher`, `--kd`), training on
MNIST images only (`--stroke-frac 0`), and, for Models 2 and 6, elastic distortion. The teacher reaches
99.5% on MNIST and 95.3% on pendigits, but its soft targets lowered the students' pen accuracy.
