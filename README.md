<a id="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]

<br />
<div align="center">
  <a href="https://mraad.github.io/neural_canvas/">
    <img src="assets/no_bg_logo.png" alt="Neural Canvas logo" width="550" height="300">
  </a>
  <h3 align="center">Neural Canvas: Neural Network Visualizer</h3>
  <p align="center">
    Draw a digit or a sketch. Watch seven small neural networks process it, live, in your browser.
    <br /><br />
    <a href="https://mraad.github.io/neural_canvas/"><strong>Open the live demo</strong></a>
    &middot;
    <a href="https://github.com/mraad/neural_canvas/issues/new?labels=bug">Report a bug</a>
    &middot;
    <a href="https://github.com/mraad/neural_canvas/issues/new?labels=enhancement">Request a feature</a>
  </p>
</div>

> **About this fork.** This repository is a fork of
> [Neural Canvas by Muhammad Essa](https://github.com/MuhammadEssa2002/neural_canvas).
> In this fork, all seven models are retrained with the board's own preprocessing, and the code has a test.
> The [Training](#training) section and [`training/README.md`](training/README.md) explain the changes.
> The original project is the reference for the design of the application.

## Contents

1. [What Neural Canvas does](#what-neural-canvas-does)
2. [Start the application](#start-the-application)
3. [Use the application](#use-the-application)
4. [The models](#the-models)
5. [How the board makes the model input](#how-the-board-makes-the-model-input)
6. [How the application runs a model](#how-the-application-runs-a-model)
7. [Accuracy and limitations](#accuracy-and-limitations)
8. [Training](#training)
9. [Test the code](#test-the-code)
10. [Weight file format](#weight-file-format)
11. [Add a model](#add-a-model)
12. [Project structure](#project-structure)
13. [License and data licenses](#license-and-data-licenses)
14. [Credits](#credits)

Open work: see [`TODO.md`](TODO.md).

## What Neural Canvas does

Neural Canvas is a web page. You draw on a board with the mouse or a finger. The page sends the drawing to a
small neural network (a "model") and shows every layer of the model while you draw.

- The page runs all calculations in your browser. It does not send data to a server.
- The page uses [p5.js](https://p5js.org/) 1.11.10 to draw and [Math.js](https://mathjs.org/) 14.0.1 for matrix math.
- Each model is a JSON file of weights. The forward pass is plain JavaScript (`Z = W·A + b`).
- The page has seven models: four digit classifiers, one digit comparator (a Siamese network), one
  convolutional digit classifier and one sketch classifier.

![Model 1 with a drawn 7](assets/docs/model-1.jpg)

*Figure 1. Model 1. The board is on the left. The hidden layers are in the middle. The output layer and
the prediction are on the right.*

## Start the application

The page must come from a web server. A browser blocks the weight files when you open `index.html`
directly from the disk.

### Use the live demo

1. Open https://mraad.github.io/neural_canvas/ in a browser.

### Run the application on your computer

Prerequisites:

- A current browser (Chrome, Edge, Firefox or Safari).
- Python 3, or Node.js.
- An internet connection when the page loads. The page gets p5.js and Math.js from the jsDelivr CDN.

Procedure:

1. Clone the repository:
   ```sh
   git clone https://github.com/mraad/neural_canvas.git
   ```
2. Go to the project folder:
   ```sh
   cd neural_canvas
   ```
3. Start a web server:
   ```sh
   python3 -m http.server 8000
   ```
4. Open `http://localhost:8000` in the browser.

If the page shows "Failed to load", check the internet connection. If the page shows "Still loading..."
for more than 20 seconds, make sure that you opened the page through the web server.

## Use the application

### Draw and read the result

1. Push a number key from `1` to `7` to select a model.
2. Draw in the board with the mouse button pushed (or with a finger).
3. Read the prediction on the right.
4. Push `c` to clear the board.

The model runs again each time the drawing changes. The values in the layers change while you draw.

### Controls

| Key | Action |
|-----|--------|
| `1` to `7` | Select model 1 to 7 |
| `c` | Clear the board (both boards in model 5) |
| `f` | Show the next background |
| `l` | Show or hide the connection lines |
| `n` | Show or hide the labels |
| `h` | In model 7, show or hide the list of the 20 things that the model can recognize |
| `r` | Open this repository in a new tab |

### Get good results

- Draw large and in the center of the board.
- Use one continuous stroke for each part of the digit.
- In model 5, draw one digit on each board.
- In model 7, push `h` to see what you can draw.

## The models

All models use 28×28 input (784 values from 0 to 1). The hidden layers use ReLU. The tests in the
table use data that the model did not see during training. "Handwriting" is the UCI pen-based digits
test set: real tablet strokes from 14 writers, drawn through the board's preprocessing.

| Model | Recognizes | Architecture | Parameters | Loss | Main test result |
|---|---|---|---|---|---|
| 1 | Digits 0–9 | 784 → 20 → 20 → 10, raw scores | 16,330 | Mean squared error | MNIST 94.5%, handwriting 80.6% |
| 2 | Digits 0–9 | 784 → 40 → 40 → 10, softmax | 33,450 | Cross-entropy | MNIST 98.5%, handwriting 91.1% |
| 3 | Eastern Arabic-Indic digits ٠–٩ | 784 → 20 → 20 → 15 → 10, softmax | 16,595 | Cross-entropy | MADBase 98.3% |
| 4 | Persian digits ۰–۹ | 784 → 20 → 20 → 15 → 10, softmax | 16,595 | Cross-entropy | Hoda 97.4% |
| 5 | Same digit or not (two drawings) | 784 → 40 → 40 → 40 → 32, unit-length embedding | 35,992 | Contrastive | Pair accuracy: MNIST 98.5%, handwriting 94.6% |
| 6 | Digits 0–9 | Conv 3×3×8 → max pool 2×2 → 1,352 → 40 → 40 → 10, softmax | 56,250 | Cross-entropy | MNIST 99.1%, handwriting 92.9% |
| 7 | 20 sketch classes (Quick, Draw!) | Conv 3×3×16 → pool → conv 3×3×32 → pool → 800 → 60 → 40 → 20, softmax | 56,120 | Cross-entropy | Quick, Draw! 96.5% |

All models are trained with JAX and mini-batch Adam, batch size 256. Models 1 to 6 use 40,000 steps.
Model 7 uses 100,000 steps. The [Training](#training) section gives the data and the method.

### Model 1: digits, mean squared error

Model 1 is the smallest digit classifier. Its output layer gives raw scores, not probabilities. The
training loss is the mean squared error between the scores and the one-hot label. The prediction is
the output with the highest score.

![Model 1](assets/docs/model-1.jpg)

### Model 2: digits, softmax

Model 2 has the same layout as model 1, with 40 neurons in each hidden layer. Its output layer uses
softmax, so the 10 outputs are probabilities with a sum of 1. The screen shows 12 of the 40 neurons in
each hidden layer. Dots stand for the other neurons.

Models 1 and 2 use the same JavaScript class, `Model_1`. The option `softmax: true` makes model 2.

![Model 2](assets/docs/model-2.jpg)

### Model 3: Eastern Arabic-Indic digits

Model 3 recognizes the digits ٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩. It has three hidden layers. It shows the prediction
in the Noto Naskh Arabic font. The figure shows the digit ٧ (seven).

![Model 3 with the digit seven](assets/docs/model-3.jpg)

### Model 4: Persian digits

Model 4 has the same layout as model 3. It recognizes the Persian digits ۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹. The Persian
glyphs for 4, 5 and 6 are different from the Arabic-Indic glyphs. Model 4 shows the prediction in the
Parastoo font. The figure shows the digit ۸ (eight).

Models 3 and 4 use the same JavaScript class, `Model_3`. `sketch.js` gives each model its glyphs, font
and title.

![Model 4 with the digit eight](assets/docs/model-4.jpg)

### Model 5: Siamese network

Model 5 does not classify. It has two boards. The same network (shared weights) changes each drawing
into a 32-value embedding. The page scales each embedding to length 1. The Euclidean distance between
the two embeddings is from 0 to 2.

- A small distance means that the model sees the same digit.
- A large distance means that the model sees two different digits.
- On real handwriting, pairs of the same digit have a median distance of 0.02.
- Pairs of different digits have a median distance of 0.96.
- A distance of less than about 0.74 is the best limit for "same digit".

The bar on the right shows the distance. The bar length and the bar color change with the distance:

| Distance | Bar color | Meaning |
|---|---|---|
| 0 to 0.25 | Green | Same digit |
| 0.25 to 0.737 | Green, then blue | Same digit, less sure near 0.737 |
| 0.737 | Blue | The limit between "same" and "different" |
| 0.737 to 1.0 | Blue, then red | Different digits, more sure near 1.0 |
| 1.0 or more | Red | Different digits |

The limit 0.737 is the trained threshold in `training/results/m5_el0_th0_s0.metrics.json`. The value
is also in `getColor()` in `models/model_5/model_5.js`. When you change the model 5 weights, change this
value too. The figure shows a 7 and a 1 at a distance of 0.97.

![Model 5 with a 7 and a 1](assets/docs/model-5.jpg)

### Model 6: convolutional digits

Model 6 is a convolutional neural network (CNN). Eight 3×3 filters move over the 28×28 input (stride 1,
no padding). This gives eight 26×26 feature maps. ReLU and 2×2 max pooling make them 13×13. The 1,352
pooled values (13 × 13 × 8, in height, width, channel order) go to two dense layers of 40 neurons and
a softmax output.

The screen shows each filter in three steps: before ReLU, after ReLU and after pooling. Before ReLU,
mid-gray is zero, light is positive and dark is negative. The page scales each map to its own maximum.
You can compare brightness in one map. You cannot compare brightness between two filters.

![Model 6 with feature maps](assets/docs/model-6.jpg)

### Model 7: sketches

Model 7 classifies sketches into 20 classes from the Quick, Draw! dataset: apple, eye, cell phone, hat,
face, moon, sun, cup, ice cream, pencil, ear, book, lollipop, leaf, t-shirt, car, palm tree, tree, line
and mountain. It has two convolution blocks (16 filters, then 32 filters, each with ReLU and 2×2 max
pooling), two dense layers of 60 and 40 neurons and 20 softmax outputs. The screen shows the maps of all
16 first-layer filters and all 32 second-layer filters after ReLU. The prediction box shows the class name.

![Model 7 with a drawn sun](assets/docs/model-7.jpg)

Push `h` to show the 20 classes below the board. Push `h` again to show the model information.

![Model 7 with the class list](assets/docs/model-7-classes.jpg)

## How the board makes the model input

The models were trained on 28×28 images. A drawing on the board is larger and has a different stroke
width. The board changes the drawing into model input in the same way that MNIST was made. The
function `strokesToInput()` in `drawingboard/drawingboard.js` does this work.

1. The board records each stroke as a list of points (a polyline). It keeps a point only after the pen
   moves 2 pixels on the internal 280×280 buffer. It always keeps the point where the pen lifts.
2. The function finds the box around all points.
3. The function scales the drawing so that the box and the stroke fit in 20×20 cells.
4. The function draws the strokes into the 28×28 grid with a round pen of width 2.4 cells. A cell gets
   the value 1 inside the stroke. The value falls to 0 over the last cell at the edge of the stroke.
5. The function calculates the center of mass of the result.
6. The function draws the strokes again, moved so that the center of mass is at the center of the grid.
   The move stops where the drawing would go out of the grid.

Step 6 has a limit for each direction. The limit keeps the pen edge (half the pen width plus the
0.5-cell falloff) inside the grid. Without the limit, a top-heavy 7 has its center of mass high, the
move goes down, and the end of the tail goes out of the grid.

The stroke width of 2.4 cells gives a measured width of 1.97 cells. MNIST digits have a median width of
1.95 cells. Because of steps 3 and 4, the size and position of your drawing have almost no effect.

![A large 7 and a small 7 give almost the same input](assets/docs/preprocessing.png)

*Figure 2. Left: the board. Right: the 28×28 model input, one square for each cell. Top: a large 7 in
the center. Bottom: a small 7 in the corner. The two inputs are almost the same.*

`training/strokes.py` contains a Python copy of `strokesToInput()`. The training scripts use this copy to
make training data, so the models see the same input in training and in the browser. The test makes sure
that the two copies give the same values.

## How the application runs a model

### Files and load order

`index.html` loads the scripts as plain global scripts, in this order:

1. p5.js and Math.js from the jsDelivr CDN, with Subresource Integrity (SRI) hashes.
2. `sketch.js`: the board, the controls, the scaling and the main draw loop.
3. `drawingboard/drawingboard.js`: the `DrawingBoard` class and `strokesToInput()`.
4. `models/nn.js`: shared math functions (`softmax`, `conv2d`, `maxPool`, `flattenHWC`, `featureMap`),
   `MatrixBoard`, which draws one feature map, and the drawing functions that all models use (see
   [Shared drawing functions](#shared-drawing-functions)).
5. `models/model_1/model_1.js`, `model_3.js`, `model_5.js`, `model_6.js` and `model_7.js`.

`sketch.js` loads the seven JSON weight files in `preload()`. It makes the list `mods` in `setup()`.
The variable `active` is the index of the selected model in `mods`.

### Each frame

The page draws 30 frames each second in a design space of 1600 × 900 units. It scales this space to the
window.

1. `sketch.js` gets the input from the board with `getInputVector()`.
2. The board returns a new input object only when the drawing changes.
3. The model calls `forward()` only when it gets a new input object.
4. `forward()` calculates all layers and keeps the values.
5. `draw()` shows the layers with the kept values.

The board keeps one cached input matrix in `_mat`. A new point, a new stroke or `clear()` sets `_mat` to
`null`. The next call to `getInputVector()` runs `strokesToInput()` and makes a new matrix. All other
calls return the same matrix. The models compare the matrix object with `X1 !== this._lastX`, so they do
not compare 784 values in each frame.

### Shared drawing functions

`models/nn.js` contains four drawing functions. The model files use them for all repeated parts of the
screen. Each function calls `push()` and `pop()`, so it does not change the drawing style of the caller.

| Function | What it draws | Used by |
|---|---|---|
| `drawColumn(pos, values, opts)` | One layer: a box with the value for each neuron, or a small circle for a hidden neuron | Models 1 to 7 |
| `drawLinks(a, b, values, rgb, alpha, lo, hi)` | A line from each neuron in layer `a` to each neuron in layer `b` | Models 1 to 7 |
| `drawInputLines(cells, xs, nodes, alpha)` | A line from every 15th input cell to each first-layer neuron | Models 1 to 4 |
| `label(text, x, y, size)` | Centered gray text, for example a layer name | Models 1 to 7 |

![Layers of model 3 drawn with drawColumn and drawLinks](assets/docs/layers.jpg)

*Model 3 layers. Each column is one `drawColumn()` call. The three circles in a column are the `dots`
rows. Each set of lines between two columns is one `drawLinks()` call. The lines go brighter to the
neurons with high values.*

`drawColumn()` options:

- `rgb`: the layer color at full strength.
- `range`: the value that gets full strength. Smaller values get a darker box.
- `cap`: the highest strength, from 0 to 1. The light pink layers use 0.6, so the white text stays
  readable.
- `w`, `h`, `radii`, `size`: box width, box height, corner radii and text size.
- `dots`: `[first, count]`. These rows show a small circle in place of a box. The circles show that the
  layer has more neurons than the screen shows.

`drawLinks()` gives each line the color `rgb`. The alpha of a line to neuron `b[i]` is
`map(values[i], lo, hi, 0, 1) × alpha`. The default values are `alpha = 255`, `lo = 0` and `hi = 0.8`.
A neuron with a high value gets bright lines. A neuron with the value `lo` or less gets no visible lines.

Model 5 shows two drawings in the same layers. Its first three layers have two values in each box, so
model 5 draws these boxes and their lines in its own loops.

### Performance

The values below are from headless Chrome on an Apple M4 Max laptop. They include the time to put the
frame on the screen.

| Model | Frame, no change | Frame, while you draw |
|---|---|---|
| 1 | 4.9 ms | 5.9 ms |
| 5 | 6.3 ms | 7.3 ms |
| 6 | 4.9 ms | 8.4 ms |
| 7 | 5.5 ms | 12.3 ms |

A frame has a budget of 33 ms at 30 frames each second. The `strokesToInput()` time increases with the
number of points: 1.3 ms for 100 points, 5.1 ms for 500 points.

## Accuracy and limitations

The test results in [The models](#the-models) come from test data. A drawing in the browser can give a
different result.

- The board preprocessing makes size, position and stroke width almost the same as in the training
  data. A very unusual handwriting style can still give a wrong prediction.
- For models 1, 2 and 6, the best estimate of browser accuracy is the handwriting test (real tablet
  strokes): 80.6%, 91.1% and 92.9%.
- Models 3 and 4 have no real pen data for test. Their training data has images and strokes that
  follow the skeleton of each image. The skeleton-stroke test gives 95.3% (model 3) and 95.6% (model 4).
- In model 7, some classes look alike when you draw quickly, for example tree and palm tree.
- The model 5 bar color uses a fixed threshold of 0.737. The page does not read this value from the
  weight file.

This project shows how a neural network works. It is not a production digit recognizer.

## Training

The page does not train. Training runs on a GPU machine with JAX. Only the JSON weight files come back
to the browser. [`training/README.md`](training/README.md) gives the commands, the hardware and the
results of each run.

### Training data

![Samples of the training data](assets/docs/data-samples.png)

*Figure 3. One sample for each label, as the model sees it. Rows from top to bottom: MNIST images,
MNIST digits as pen strokes (de Jong), UCI pen-based digits, Quick, Draw! (the first 10 classes),
MADBase skeleton strokes, Hoda skeleton strokes.*

| Model | Training data | Selection data (picks the run) | Test data |
|---|---|---|---|
| 1, 2, 5, 6 | MNIST images (54,000) and the same digits as pen strokes (de Jong), half of each batch | UCI pen digits, 30 writers | UCI pen digits, 14 other writers; MNIST test images |
| 3 | MADBase images and their skeleton strokes | Last 10% of the MADBase training set | MADBase test set (10,000) |
| 4 | Hoda images and their skeleton strokes | Last 10% of the Hoda training set | Hoda test set (20,000) |
| 7 | Quick, Draw! strokes, 30,000 for each class | 3,000 for each class | 3,000 for each class |

The training scripts draw all strokes with the Python copy of the board's preprocessing. This makes
the training input the same as the browser input.

### Method

- Each image gets a random rotation, shear, scale and shift. Some runs also use elastic distortion or
  thicker and thinner strokes.
- Each stroke drawing gets a random rotation, shear and aspect change before it is drawn. Model 7 also
  gets a random left-right flip.
- Softmax models get a temperature that is fit on the selection data. The temperature is put into the
  last layer of the JSON file, so the browser code does not change.
- Model 5 uses a contrastive loss on unit-length embeddings, with a margin of 1.0.
- For each model, several runs use different settings and seeds on four GPUs at the same time. The run
  with the best selection result goes into the JSON file. No run is picked by a test result.

### Results

| Model | Previous weights | New weights | Test |
|---|---|---|---|
| 1 | 77.4% | 80.6% | Handwriting, 14 writers |
| 2 | 90.5% | 91.1% | Handwriting, 14 writers |
| 3 | 90.0% | 95.3% | MADBase skeleton strokes |
| 4 | 51.8% | 95.6% | Hoda skeleton strokes |
| 5 | 93.6% | 98.4% | Pair ROC AUC, handwriting |
| 6 | 89.8% | 92.9% | Handwriting, 14 writers |
| 7 | 71.7% | 96.5% | Quick, Draw! test drawings |

After the edge limit in step 6 of the board preprocessing, all seven models were trained again with the
new input. No model improved by more than 0.06 points. The weights in this table score the same on the
new input, so they did not change.

These methods did not help on real handwriting: distillation from a larger teacher model, elastic
distortion for models 2 and 6, and training on MNIST images only. `training/results/` contains the
results of all runs.

### Train a model again

1. Read [`training/README.md`](training/README.md).
2. Prepare a GPU machine with the software in that file.
3. Download the data with the commands in that file.
4. Run `prep_data.py` (and `prep_quickdraw.py` or `prep_images.py` for models 7, 3 and 4).
5. Run `train_jax.py` with the options in the "Shipped runs" table of that file.
6. Run `summarize.py` to compare the runs.
7. Copy the JSON file of the best run into `models/model_N/mnist_model_N.json`.
8. Run the test.

## Test the code

The test runs the board preprocessing and the forward pass of each model in Node.js. It compares the
results with NumPy copies.

Prerequisites: Node.js 18 or newer.

1. Go to the project folder.
2. Run the test:
   ```sh
   node tests/forward.test.mjs
   ```
3. Make sure that the last line is `all checks passed`.

The test does 27 checks: 6 drawings through `strokesToInput()`, 3 inputs through each of models 1, 2, 3,
4, 6 and 7, and 3 drawing pairs through model 5. The first run downloads Math.js into `tests/.cache/`.
The test makes sure that the file has the same SRI hash as in `index.html`.

When you change a weight file, make the expected values again before you run the test. This step needs
Python 3 and NumPy:

```sh
python3 tests/make_fixtures.py
```

## Weight file format

Each JSON file contains the weights and biases of all layers. A dense weight `Ln` has the shape
(neurons in layer n, neurons in layer n−1). A dense bias `bn` is a column of the same height.

Models 1 and 2 (three layers):

```json
{ "L1": [[...]], "b1": [[...]], "L2": [[...]], "b2": [[...]], "L3": [[...]], "b3": [[...]] }
```

Models 3, 4 and 5 (four layers) add `L4` and `b4`. In model 5, `L4` gives the 32-value embedding. The
page scales the embedding to length 1.

Model 6 starts with a convolution kernel:

```json
{ "K1": [[[[...]]]], "b1": [...], "L2": [[...]], "b2": [[...]], "L3": [[...]], "b3": [[...]], "L4": [[...]], "b4": [[...]] }
```

- `K1` has the shape (3, 3, 1, 8): kernel height, kernel width, input channels, filters.
- `b1` has one bias for each filter.
- `L2` has the shape (40, 1352). It takes the 13 × 13 × 8 pooled output in height, width, channel order.
- `L3` has the shape (40, 40). `L4` has the shape (10, 40).

Model 7 has two convolution kernels. Its dense layers are `L3` to `L5`:

```json
{ "K1": [[[[...]]]], "b1": [...], "K2": [[[[...]]]], "b2": [...], "L3": [[...]], "b3": [[...]], "L4": [[...]], "b4": [[...]], "L5": [[...]], "b5": [[...]] }
```

- `K1` has the shape (3, 3, 1, 16). `K2` has the shape (3, 3, 16, 32).
- `L3` has the shape (60, 800). It takes the 5 × 5 × 32 pooled output in height, width, channel order.
- `L4` has the shape (40, 60). `L5` has the shape (20, 40).

## Add a model

Rules for a new model:

- Train with NumPy, JAX or MATLAB.
- Use 4 hidden layers or fewer, including convolution layers.
- Use 60 neurons or fewer in each dense hidden layer.
- Write the forward pass with plain matrix math, as the other models do.

Procedure:

1. Make the folder `models/model_8/`.
2. Put the weight file `mnist_model_8.json` in the folder.
3. Copy the nearest model file into the folder as `model_8.js`. Use `model_5.js` for two inputs,
   `model_6.js` for one convolution layer and `model_7.js` for two convolution layers.
4. Change the layer sizes, the neuron positions, the labels and the information text. Use
   `drawColumn()`, `drawLinks()`, `drawInputLines()` and `label()` from `models/nn.js` for the layers,
   the lines and the text.
5. Give the model a `forward()` method that returns the output layer.
6. Add a `<script>` tag for the file in `index.html`, after `models/nn.js`.
7. Load the JSON file in `preload()` in `sketch.js`.
8. Add the model to the list `mods` in `setup()`.
9. Add the number key to the key check in `keyPressed()`.
10. Add the model to `tests/make_fixtures.py` and `tests/forward.test.mjs`.
11. Run `python3 tests/make_fixtures.py`.
12. Run `node tests/forward.test.mjs`.
13. Add the model to the table in [The models](#the-models).

For labels that are not digits, map the output index to your characters. `Model_3` does this with the
option `digits`.

## Project structure

```
.
├── index.html                  # Page, loading screen, script order (CDN scripts with SRI hashes)
├── sketch.js                   # Boards, controls, scaling, main draw loop, model list
├── drawingboard/
│   └── drawingboard.js         # DrawingBoard class and strokesToInput() (the board preprocessing)
├── models/
│   ├── nn.js                   # Shared math, MatrixBoard, drawing functions (drawColumn, drawLinks, drawInputLines, label)
│   ├── model_1/
│   │   ├── model_1.js          # Models 1 and 2 (one class; sketch.js turns softmax on for model 2)
│   │   └── mnist_model_1.json
│   ├── model_2/
│   │   └── mnist_model_2.json
│   ├── model_3/
│   │   ├── model_3.js          # Models 3 and 4 (one class; sketch.js gives glyphs, font and title)
│   │   └── mnist_model_3.json
│   ├── model_4/
│   │   └── mnist_model_4.json
│   ├── model_5/                # Siamese network
│   ├── model_6/                # CNN, one convolution layer
│   └── model_7/                # CNN, two convolution layers, Quick, Draw! classes
├── training/
│   ├── README.md               # Training: hardware, data, commands, shipped runs
│   ├── strokes.py              # Python copy of strokesToInput() (NumPy and JAX)
│   ├── prep_data.py            # MNIST strokes and pen digits to training arrays
│   ├── prep_quickdraw.py       # Quick, Draw! strokes to training arrays (model 7)
│   ├── prep_images.py          # MADBase and Hoda images to images and skeleton strokes (models 3 and 4)
│   ├── train_jax.py            # Trains one model on one GPU
│   ├── summarize.py            # Results table and an independent check of each JSON file
│   ├── gpu_run.sh              # Runs one job on one GPU and keeps a log
│   └── results/                # Results of the shipped runs and of all runs
├── tests/
│   ├── forward.test.mjs        # Test: board preprocessing and forward passes against NumPy values
│   ├── make_fixtures.py        # Makes the expected values (tests/fixtures.json)
│   └── fixtures.json
├── assets/                     # Logo, background images, documentation images (assets/docs/)
├── fonts/                      # Roboto, Noto Naskh Arabic, Parastoo
├── TODO.md                     # Open work
└── LICENSE
```

## License and data licenses

The code is under the MIT License. See `LICENSE`. The copyright notice of the original author stays in
that file.

The weights come from these datasets:

| Dataset | Used for | License or terms |
|---|---|---|
| [MNIST](http://yann.lecun.com/exdb/mnist/) | Models 1, 2, 5, 6 | See the source page |
| [MNIST digits as stroke sequences](https://github.com/edwin-de-jong/mnist-digits-stroke-sequence-data) | Models 1, 2, 5, 6 | CC BY-SA 3.0 |
| [UCI pen-based digits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) | Selection and test | See the source page |
| [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) | Model 7 | CC BY 4.0 |
| [MADBase](https://datacenter.aucegypt.edu/shazeem) | Model 3 | Free of charge; no license stated |
| [Hoda](https://github.com/amir-saniyan/HodaDatasetReader) | Model 4 | Research and non-commercial use only |

Model 4 is trained on Hoda. Do not use the model 4 weights for commercial work.

## Credits

- Original project and design: Muhammad Essa,
  [@MuhammadEssa2002](https://github.com/MuhammadEssa2002) ·
  [MuhammadEssa2002/neural_canvas](https://github.com/MuhammadEssa2002/neural_canvas)
- This fork: [mraad/neural_canvas](https://github.com/mraad/neural_canvas)
- Libraries: [p5.js](https://p5js.org/), [Math.js](https://mathjs.org/), [NumPy](https://numpy.org/),
  [JAX](https://github.com/jax-ml/jax)
- Fonts: [Noto Naskh Arabic](https://fonts.google.com/noto/specimen/Noto+Naskh+Arabic),
  [Parastoo](https://fonts.google.com/specimen/Parastoo), [Roboto](https://fonts.google.com/specimen/Roboto)
- README layout: [Best-README-Template](https://github.com/othneildrew/Best-README-Template),
  [Img Shields](https://shields.io)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

[contributors-shield]: https://img.shields.io/github/contributors/mraad/neural_canvas.svg?style=for-the-badge
[contributors-url]: https://github.com/mraad/neural_canvas/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/mraad/neural_canvas.svg?style=for-the-badge
[forks-url]: https://github.com/mraad/neural_canvas/network/members
[stars-shield]: https://img.shields.io/github/stars/mraad/neural_canvas.svg?style=for-the-badge
[stars-url]: https://github.com/mraad/neural_canvas/stargazers
[issues-shield]: https://img.shields.io/github/issues/mraad/neural_canvas.svg?style=for-the-badge
[issues-url]: https://github.com/mraad/neural_canvas/issues
[license-shield]: https://img.shields.io/github/license/mraad/neural_canvas.svg?style=for-the-badge
[license-url]: https://github.com/mraad/neural_canvas/blob/main/LICENSE
