# Training

The browser only runs the models. Training happens offline on a GPU machine with JAX, and the
weights come back as the JSON files in `models/`. The browser code does not change when weights do.

## Files

| File | What it does |
|---|---|
| `strokes.py` | Strokes to 28×28 input. Same math as `strokesToInput()` in `drawingboard/drawingboard.js` (checked by `tests/forward.test.mjs`). NumPy version for one drawing, JAX version for batches. |
| `prep_data.py` | Turns the downloaded stroke datasets into padded segment arrays (`strokes.npz`). |
| `prep_quickdraw.py` | Quick, Draw! stroke files to segment arrays for Model 7 (`quickdraw.npz`). |
| `prep_images.py` | MADBase and Hoda images to MNIST-format images plus skeleton strokes for Models 3 and 4. |
| `train_jax.py` | Trains one browser model (1–7; Model 4 is `--model 3 --task persian`) on one GPU. |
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

## Hardware and software used

One Linux GPU machine: 4× NVIDIA RTX PRO 6000 Blackwell (96 GB each), NVIDIA driver 595 (CUDA 13.2),
96 CPU cores, about 1 TB of RAM, Python 3.12, JAX 0.12.1 installed as `jax[cuda13]` plus `numpy`,
`pyarrow` and `pillow`. A training run of 40,000 steps takes about a minute on one GPU; several runs can
share a GPU. Any CUDA GPU that JAX supports will do, only slower. If the machine's `LD_LIBRARY_PATH`
points at an older system CUDA, JAX fails to load cuDNN; `gpu_run.sh` clears that variable for its job.

## Run

Layout on the GPU machine: `~/neural_canvas_train/{code,data,runs,logs,.venv}`, with this repo's
`training/`, `tests/` and `models/` folders copied into `code/`. The venv needs `jax[cuda13]` and `numpy`.
Run every job inside tmux; independent jobs go on different GPUs at the same time.

```sh
G=~/neural_canvas_train/code/training/gpu_run.sh; R=~/neural_canvas_train
tmux new-session -d -s prep "$G 0 prep prep_data.py $R/data"
# one window per run, spread over GPUs 0-3
tmux new-session -d -s train -n m2 "$G 1 m2 train_jax.py --model 2 --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0 --out $R/runs/m2"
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

What did not help on real pen input: training on MNIST images only (`--stroke-frac 0`), elastic distortion
for Models 2 and 6, and distillation from a larger teacher network (99.5% on MNIST, 95.3% on pendigits), whose
soft targets lowered the small models' pen accuracy. The distillation code was removed afterwards; its runs
are in `results/sweeps.txt` (rows with `kd`).

## Phase 2: Models 5 and 7

- **Model 7** trains on Quick, Draw! drawings (the "simplified" stroke files, CC BY 4.0, recognized drawings
  only), rendered with the board's rasterizer: `prep_quickdraw.py`, then `train_jax.py --model 7 --task quickdraw`.
  30,000 drawings per class for training, 3,000 for validation, 3,000 for the test.
- **Model 5** trains on the digit data with a contrastive loss on unit-length embeddings (margin 1.0);
  `model_5.js` scales its embeddings to length 1 the same way. Runs are compared by pair ROC AUC on pendigits.

| Model | Command options | Validation | Test | Shipped before |
|---|---|---|---|---|
| 5 | `--model 5 --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0` | pen pair AUC 98.65 | pen pair AUC 98.36, pair accuracy 94.63 | pen pair AUC 93.55 |
| 7 | `--model 7 --task quickdraw --steps 100000 --flip 1 --seed 0` | 96.38 | 96.46 | 71.73 |

The previous Model 7 was trained on Quick, Draw!'s own 28×28 bitmaps, which are drawn differently from the
board's input; on board-style input it reached 71.7%. Full tables: `results/sweeps_phase2.txt`.

## Models 3 and 4

MADBase (Arabic, 60,000 + 10,000 images, offered free of charge, no licence stated) and Hoda (Persian,
60,000 + 20,000 images, research and non-commercial use only) have no pen data. `prep_images.py`
turns each image into MNIST format and into strokes: the digit is thinned to a one-pixel skeleton and
neighbouring skeleton pixels become segments, drawn with the board's rasterizer. Runs are picked by
skeleton-stroke validation accuracy (the last 10% of each training set); there is no real pen test.

| Model | Command options | Image test | Skeleton-stroke test | Shipped before (image / strokes) |
|---|---|---|---|---|
| 3 | `--model 3 --task arabic --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0` | 98.27 | 95.25 | 94.99 / 89.98 |
| 4 | `--model 3 --task persian --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0` | 97.41 | 95.64 | 54.86 / 51.75 |

The previous Model 4 scored 55% on Hoda: it was most likely trained on a different Persian digit set.
Full table: `results/sweeps_models34.txt`. Downloads: `madbase/{train,test}.parquet` from the Hugging Face
mirror `MagedSaeed/MADBase`, `hoda/{train,test}.cdb` from the `DigitDB` folder of HodaDatasetReader.
