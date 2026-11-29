# Training

The browser only runs the models. The training runs on a GPU machine with JAX. The training writes one
JSON weight file for each model. You copy the JSON file into `models/`. The browser code does not change
when the weights change.

## Contents

1. [Files](#files)
2. [Hardware and software](#hardware-and-software)
3. [Data](#data)
4. [Prepare the GPU machine](#prepare-the-gpu-machine)
5. [Download the data](#download-the-data)
6. [Prepare the data](#prepare-the-data)
7. [Train a model](#train-a-model)
8. [Compare the runs](#compare-the-runs)
9. [Ship a run](#ship-a-run)
10. [Shipped runs](#shipped-runs)
11. [What did not help](#what-did-not-help)

## Files

| File | What it does |
|---|---|
| `strokes.py` | Changes strokes into 28×28 input. It is a line-for-line copy of `strokesToInput()` in `drawingboard/drawingboard.js`. The NumPy version draws one drawing. The JAX version draws batches on the GPU. `tests/forward.test.mjs` makes sure that the browser version and the NumPy version give the same values. |
| `prep_data.py` | Changes the MNIST stroke sequences and the UCI pen digits into padded segment arrays (`strokes.npz`). |
| `prep_quickdraw.py` | Changes the Quick, Draw! stroke files into segment arrays for model 7 (`quickdraw.npz`). |
| `prep_images.py` | Changes the MADBase and Hoda images into MNIST-format images and skeleton strokes, for models 3 and 4. |
| `train_jax.py` | Trains one model on one GPU and writes the JSON file and a metrics file. |
| `summarize.py` | Makes a table of all runs. It also runs each JSON file through an independent NumPy forward pass. |
| `gpu_run.sh` | Runs one job on one GPU, with the correct CUDA libraries, and writes a log file. |
| `results/` | The metrics of each shipped run and the tables of all runs (`sweeps*.txt`). |

## Hardware and software

The shipped weights come from this machine:

| Part | Value |
|---|---|
| GPUs | 4× NVIDIA RTX PRO 6000 Blackwell, 96 GB each |
| Driver | NVIDIA driver 595 (CUDA 13.2) |
| CPU and memory | 96 cores, about 1 TB RAM |
| Operating system | Linux |
| Python | 3.12 |
| Python packages | `jax[cuda13]` 0.12.1, `numpy`, `pyarrow`, `pillow` |

A run of 40,000 steps takes about one minute on one GPU. Several runs can use the same GPU at the same
time. Any CUDA GPU that JAX supports can do the training. A smaller GPU is slower.

## Data

### Digit models (1, 2, 5, 6)

Each training batch has two parts. The option `--stroke-frac` sets the part of the batch that is pen
strokes. All shipped runs use 0.5.

| Dataset | Use | Notes |
|---|---|---|
| MNIST images | Training | Random rotation, shear, scale and shift. `--elastic` adds elastic distortion. `--thickness 1` makes some digits thicker or thinner. |
| MNIST stroke sequences (de Jong 2016) | Training | The MNIST digits as pen paths. `strokes.py` draws them with the board preprocessing. Training images 54,000 to 59,999 are kept out of training. Their result is `strokes_val`. |
| UCI pen-based digits, `.tra` file | Selection (`pen_val`) | Real tablet digits from 30 writers. They pick the best run. |
| UCI pen-based digits, `.tes` file | Test (`pen_test`) | Real tablet digits from 14 other writers. They give the final result. |
| MNIST test images | Test (`mnist_test`) | 10,000 images. |

The training never uses the UCI pen digits. These digits are the nearest data to a drawing in the
browser.

### Model 7

Model 7 uses the Quick, Draw! "simplified" stroke files (CC BY 4.0). `prep_quickdraw.py` keeps only the
drawings that the game recognized. It drops drawings with more than 128 segments.

| Part | Drawings for each class |
|---|---|
| Training | 30,000 |
| Selection | 3,000 |
| Test | 3,000 |

### Models 3 and 4

| Dataset | Model | Images | Terms |
|---|---|---|---|
| MADBase | 3 (Eastern Arabic-Indic) | 60,000 training, 10,000 test | Free of charge, no license stated |
| Hoda | 4 (Persian) | 60,000 training, 20,000 test | Research and non-commercial use only |

These datasets have no pen data. `prep_images.py` makes two inputs from each image:

1. An MNIST-format image: the digit fits in a 20×20 box, with its center of mass at the center of the
   28×28 grid.
2. Skeleton strokes: the function thins the digit to a skeleton of one pixel. Each pair of neighboring
   skeleton pixels becomes one segment. `strokes.py` draws the segments with the board preprocessing.

The last 10% of each training set is the selection data. There is no real pen test for models 3 and 4.

## Prepare the GPU machine

Use this folder layout on the GPU machine: `~/neural_canvas_train/{code,data,runs,logs,.venv}`.

1. Make the folders:
   ```sh
   mkdir -p ~/neural_canvas_train/{code,data,runs,logs}
   ```
2. Copy `index.html` and the `drawingboard/`, `training/`, `tests/` and `models/` folders of this
   repository into `~/neural_canvas_train/code/`. The test reads `index.html` and
   `drawingboard/drawingboard.js`.
3. Make the virtual environment:
   ```sh
   python3 -m venv ~/neural_canvas_train/.venv
   ```
4. Install the packages:
   ```sh
   ~/neural_canvas_train/.venv/bin/pip install "jax[cuda13]" numpy pyarrow pillow
   ```
5. Install tmux, if it is not installed.

If `LD_LIBRARY_PATH` points to an older CUDA, JAX cannot load cuDNN. `gpu_run.sh` removes this variable
for its job. Use `gpu_run.sh` for all jobs.

## Download the data

1. Go to the data folder:
   ```sh
   cd ~/neural_canvas_train/data
   ```
2. Download MNIST:
   ```sh
   curl -sSL -o mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
   ```
3. Download the MNIST stroke sequences:
   ```sh
   curl -sSL -o dejong.tar.gz https://github.com/edwin-de-jong/mnist-digits-stroke-sequence-data/raw/master/sequences.tar.gz
   ```
4. Download the UCI pen digits:
   ```sh
   curl -sSL -o pendigits.zip "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"
   ```
5. Unpack the stroke sequences:
   ```sh
   mkdir -p dejong && tar xzf dejong.tar.gz -C dejong
   ```
6. Unpack the pen digits:
   ```sh
   mkdir -p pendigits && (cd pendigits && python3 -m zipfile -e ../pendigits.zip .)
   ```

For model 7, put one `<class>.ndjson` file for each class into `quickdraw/`. Use the "simplified" files
of the Quick, Draw! dataset. Replace each space in a class name with `_`, for example `ice_cream.ndjson`.

For model 3, put `madbase/train.parquet` and `madbase/test.parquet` from the Hugging Face dataset
`MagedSaeed/MADBase`.

For model 4, put `hoda/train.cdb` and `hoda/test.cdb` from the `DigitDB` folder of HodaDatasetReader.

## Prepare the data

Run each job inside tmux. The first argument of `gpu_run.sh` is the GPU number. The second argument is
the name of the log file in `~/neural_canvas_train/logs/`.

1. Set two variables:
   ```sh
   G=~/neural_canvas_train/code/training/gpu_run.sh; R=~/neural_canvas_train
   ```
2. Prepare the digit strokes:
   ```sh
   tmux new-session -d -s prep "$G 0 prep prep_data.py $R/data"
   ```
3. Prepare the Quick, Draw! strokes (model 7 only):
   ```sh
   tmux new-session -d -s prepqd "$G 1 prepqd prep_quickdraw.py $R/data"
   ```
4. Prepare the MADBase and Hoda data (models 3 and 4 only):
   ```sh
   tmux new-session -d -s prepimg "$G 2 prepimg prep_images.py $R/data"
   ```
5. Read the log files. Make sure that each job writes its `.npz` file.

## Train a model

`train_jax.py` trains one model. Model 4 uses `--model 3 --task persian`.

| Option | Default | What it does |
|---|---|---|
| `--model` | (required) | 1, 2, 3, 5, 6 or 7 |
| `--task` | `digits` | `digits`, `quickdraw`, `arabic` or `persian` |
| `--steps` | 40000 | Number of training steps |
| `--batch` | 256 | Batch size |
| `--lr` | 0.002 | Start learning rate. The rate falls to 0 with a cosine schedule. |
| `--stroke-frac` | 0.5 | Part of each batch that is pen strokes |
| `--elastic` | 0 | Elastic distortion strength for images. 0 is off. |
| `--thickness` | 0 | 1 makes some images thicker or thinner |
| `--flip` | 1 | Model 7: 1 flips some drawings left to right |
| `--seed` | 0 | Random seed |
| `--data` | `~/neural_canvas_train/data` | Data folder |
| `--out` | (required) | Output path. The run writes `<out>.json` and `<out>.metrics.json`. |

Each softmax model gets a temperature after training. The temperature comes from the selection data.
The training puts the temperature into the last layer of the JSON file, so the browser code does not
change. Model 5 uses a contrastive loss on unit-length embeddings, with a margin of 1.0.

1. Start a tmux session with one run:
   ```sh
   tmux new-session -d -s train -n m2 "$G 1 m2 train_jax.py --model 2 --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0 --out $R/runs/m2"
   ```
2. Add a window for each other run. Put the runs on different GPUs (0 to 3):
   ```sh
   tmux new-window -t train -n m6 "$G 2 m6 train_jax.py --model 6 --stroke-frac 0.5 --elastic 0 --thickness 1 --seed 1 --out $R/runs/m6"
   ```
3. Read the log file of each run. The log shows the loss every 2,000 steps.

## Compare the runs

1. Run the summary:
   ```sh
   tmux new-session -d -s sum "$G 0 summary summarize.py $R/runs $R/code/models"
   ```
2. Read `~/neural_canvas_train/logs/summary.log`.
3. Make sure that the NumPy result of each run agrees with its JAX result. The difference must be
   0.03 points or less.

## Ship a run

Do this procedure on your computer, in your copy of this repository. It needs Python 3 with NumPy
(`pip install numpy`) and Node.js 18 or newer.

1. Find the run with the best selection result for the model: `pen_val` for models 1, 2 and 6, pen pair
   AUC for model 5, and the selection accuracy for models 3, 4 and 7. Do not pick a run by a test result.
2. Go to the root folder of your copy of this repository:
   ```sh
   cd path/to/neural_canvas
   ```
3. Copy the `.json` file of the run from `~/neural_canvas_train/runs/` on the GPU machine to
   `models/model_N/mnist_model_N.json`.
4. Make the expected test values again:
   ```sh
   python3 tests/make_fixtures.py
   ```
5. Run the test:
   ```sh
   node tests/forward.test.mjs
   ```
6. Make sure that the last line is `all checks passed`.
7. For model 5, copy the `threshold` value from the metrics file into `getColor()` in
   `models/model_5/model_5.js`.
8. Change the accuracy text of the model. Models 1 to 4 get it from `sketch.js`. Models 5, 6 and 7 have
   it in their own model file.

## Shipped runs

### Models 1, 2 and 6

These runs were picked by `pen_val` from the 60 runs of sweeps 2 and 3 (`results/sweeps.txt`).

| Model | Command options | pen_val | pen_test | MNIST test |
|---|---|---|---|---|
| 1 | `--model 1 --stroke-frac 0.5 --elastic 34 --thickness 0 --seed 0` | 84.68 | 80.59 | 94.45 |
| 2 | `--model 2 --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0` | 93.26 | 91.05 | 98.46 |
| 6 | `--model 6 --stroke-frac 0.5 --elastic 0 --thickness 1 --seed 1` | 95.38 | 92.91 | 99.11 |

### Models 5 and 7

| Model | Command options | Selection | Test | Previous weights |
|---|---|---|---|---|
| 5 | `--model 5 --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0` | Pen pair AUC 98.65 | Pen pair AUC 98.36, pair accuracy 94.63 | Pen pair AUC 93.55 |
| 7 | `--model 7 --task quickdraw --steps 100000 --flip 1 --seed 0` | 96.38 | 96.46 | 71.73 |

The previous model 7 was trained on the 28×28 bitmaps of Quick, Draw!. Those bitmaps are drawn in a
different way than the board input. On board input, the previous model 7 gets 71.7%. All runs:
`results/sweeps_phase2.txt`.

### Models 3 and 4

| Model | Command options | Image test | Skeleton-stroke test | Previous weights (image / strokes) |
|---|---|---|---|---|
| 3 | `--model 3 --task arabic --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0` | 98.27 | 95.25 | 94.99 / 89.98 |
| 4 | `--model 3 --task persian --stroke-frac 0.5 --elastic 0 --thickness 0 --seed 0` | 97.41 | 95.64 | 54.86 / 51.75 |

The previous model 4 gets 55% on Hoda. It was probably trained on a different Persian digit set. All
runs: `results/sweeps_models34.txt`.

### Retrain with the edge limit

The board preprocessing now stops the center-of-mass move at the edge of the grid. All seven models were
trained again with this input. No model improved by more than 0.06 points. The shipped weights score the
same on the new input, so they did not change.

## What did not help

These methods made the result on real pen digits worse:

- Training on MNIST images only (`--stroke-frac 0`).
- Elastic distortion for models 2 and 6.
- Distillation from a larger teacher network. The teacher got 99.5% on MNIST and 95.3% on the pen
  digits. Its soft targets made the pen accuracy of the small models lower. The distillation code is
  removed. Its runs are in `results/sweeps.txt`, in the rows with `kd`.
