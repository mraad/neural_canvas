# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Static, client-side p5.js app that visualizes the live forward pass of seven small pre-trained networks (MNIST digits, Arabic-Indic digits, Persian digits, a Siamese net, two CNNs, a Quick, Draw! sketch classifier). No build system, no package manager, no linter. All seven models' weights are trained offline with JAX on a GPU machine; the code is in `training/` (see `training/README.md`). Deployed via GitHub Pages: https://mraad.github.io/neural_canvas/ (fork of MuhammadEssa2002/neural_canvas)

## Run

A static server is required (p5 `preload()` fetches JSON/fonts/images, which `file://` blocks). p5.js 1.11.10 and Math.js 14.0.1 come from the jsDelivr CDN.

```sh
python -m http.server 8000   # then open http://localhost:8000
```

Verify changes by loading the page and switching models with keys `1`–`7` (`c` clear, `f` background, `l` lines, `n` labels, `h` Model 7 class list).

## Test

```sh
node tests/forward.test.mjs        # each model's forward() vs NumPy reference; fetches Math.js from the CDN, checks its SRI hash
python3 tests/make_fixtures.py     # regenerate tests/fixtures.json after changing weights (needs NumPy)
```

The test loads `models/nn.js` and the model files into a Node `vm` context, with only `color()` stubbed. Keep `forward()` free of p5 calls so this works. There is no single-test filter: the script runs all 27 checks in about a second.

## Architecture

- `index.html` loads scripts as plain globals, in order: `sketch.js`, `drawingboard/drawingboard.js`, `models/nn.js`, `models/model_N/model_N.js`. The CDN scripts carry SRI `integrity` hashes, so a version bump needs a new hash. No modules: every class and variable is global. `hideLoadingScreen()` is defined inline in `index.html` and called at the end of `setup()`.
- `sketch.js` owns everything shared: `preload()` loads all 7 JSON weight files, fonts, backgrounds; `setup()` builds `mods` (7 entries); `active` is the 0-based index into `mods`. Models 1 and 2 are both `Model_1` (options `{softmax, accuracy}`), and Models 3 and 4 are both `Model_3` (options `{digits, font, title, accuracy}`); `sketch.js` passes the options. There is no `model_2.js` or `model_4.js`.
- Coordinates: everything is drawn in a fixed 1600×900 design space (`DESIGN_W`/`DESIGN_H`), scaled by `S` and offset by `OX`/`OY` in `draw()`. Mouse input must go through `mx()`/`my()` to convert to design coordinates. Hard-coded neuron positions in model files are design coordinates.
- `DrawingBoard` (`drawingboard/drawingboard.js`): draws into a 280×280 buffer. It also keeps the strokes as polylines (`this.strokes`). `getInputVector()` calls the pure function `strokesToInput()` (bottom of `drawingboard.js`), which builds the model input from those polylines, not from the screen pixels. `training/strokes.py` is a line-for-line Python port used to render training data; `tests/forward.test.mjs` checks they agree, so change both together. It scales them to fit 20×20 with the stroke included, redraws them at a fixed `STROKE` width (2.4 model px, which matches MNIST's median width), then shifts the result so its center of mass is centered. Changing `STROKE` or this pipeline changes what every model sees. `getInputVector()` returns a cached 784×1 Math.js matrix (`_mat`; a new point, stroke or `clear()` sets it to `null`) and returns a **new object only when the drawing changes**. `getCellPositions()` returns cell centers as `{x, y}`.
- Three boards: `board1` for single-input models; `board2`/`board3` only for Model 5 (Siamese).
- Each model class has a constructor, `forward(X)` and `draw(...)`. The constructor takes the parsed JSON, wraps the weights in `math.matrix` and precomputes neuron screen positions. `forward(X)` does the math only (`Z = W·A + b`, ReLU, softmax) and returns the output layer. `draw(...)` calls `forward` only when `X1 !== this._lastX`, which relies on the board's new-object-on-change contract. It then renders every frame.
- `draw()` dispatch in `sketch.js` is special-cased by index:
  - `active === 4` (Model 5): `draw(vecA, vecB, cellsA, cellsB, show_lines, show_labels)`.
  - Others: `draw(vec, cells, show_lines, show_labels)`.
- `models/nn.js` holds the shared helpers: `softmax`, `conv2d`, `maxPool`, `flattenHWC` (height, width, channel order, as trained in JAX), `featureMap`, `MatrixBoard`, and the drawing helpers every model uses: `drawColumn` (a layer of neuron boxes), `drawLinks` / `drawInputLines` (connection lines) and `label` (gray layer names). `MatrixBoard` draws one feature map as a small `p5.Image`. The CNN models fill their boards in `updateMaps()` from the same centered input they classify, only when the input changes.

## Weight JSON format

- Dense: `Ln` shape `(out, in)`, `bn` column vector. Models 1–2: `L1..L3`; Models 3–5: `L1..L4`.
- Model 6: `K1` `(3,3,1,8)`, `b1` per-filter; `L2` `(40,1352)` expects flatten in height, width, channel order; then `L3`, `L4`.
- Model 7: `K1` `(3,3,1,16)`, `K2` `(3,3,16,32)`. The JSON dense keys are `L3..L5`/`b3..b5`, but the class stores them as `this.L2..L4`/`this.b2..b4`, and the conv biases as `this.c1`/`this.c2`.

## Adding a model (from README)

1. Add `models/model_N/model_N.js` + `mnist_model_N.json`. Copy the closest existing model: `model_5.js` for two inputs, `model_6.js` for one conv layer, `model_7.js` for two. For non-digit labels, map the index to characters the way `Model_3` uses `opts.digits`. Add any needed font to `fonts/` and to `preload()`.
2. Register in four places: `<script>` tag in `index.html`; `loadJSON` in `preload()`; `mods` array in `setup()`; key check string in `keyPressed()` (currently `"1234567"`). Update `draw()` dispatch if it needs special inputs, and the on-screen help text in `draw()`.
3. Add the model to `tests/make_fixtures.py` and `tests/forward.test.mjs`. Regenerate the fixtures and run the test.
4. Update the README Models table.

Contribution constraints stated in README: train with NumPy, JAX or MATLAB only; at most 4 hidden layers (counting conv layers); at most 60 neurons per dense hidden layer; forward pass in plain Math.js matrix ops matching the existing models.
