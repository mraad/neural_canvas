# TODO

Open work for this fork. Each item gives the reason. Items are in order of value in each group.

## Model input

- [ ] **Stop the clipping of tall digits.** The center-of-mass shift in `strokesToInput()` can move a
  top-heavy digit, for example 7, so far down that the end of its tail goes out of the 28×28 grid.
  Limit the shift so that the box of the drawing stays in the grid. Change `drawingboard/drawingboard.js`
  and `training/strokes.py` together. Then train all models again, because the training data has the
  same clipping.
- [ ] **Measure the cost of long drawings again.** `strokesToInput()` checks every pixel against every
  segment. The board now keeps fewer points, but this change has no measurement on a real long scribble.
  If a frame takes more than 33 ms, check only the segments near each pixel.

## Models and data

- [ ] **Collect real browser drawings.** Add an opt-in button that saves a drawing with its label.
  Use the drawings as a test set. Models 3 and 4 have no real pen test data now.
- [ ] **Improve model 1 on real handwriting (80.6%).** Model 1 has 20 neurons in each hidden layer
  and an MSE loss. Try other augmentation within the rules (4 hidden layers or fewer, 60 neurons or
  fewer for each dense layer). Keep the MSE loss, because model 1 shows MSE.
- [ ] **Replace the Hoda data for model 4, or keep the restriction.** Hoda is for research and
  non-commercial use only. Find a Persian digit dataset with a permissive license, or keep the note in
  the README.
- [ ] **Confirm the licenses of MNIST and the UCI pen-based digits.** The README says "See the source
  page" for these two datasets.
- [ ] **Confirm that training gives the same weights again.** Run one shipped configuration from
  `training/README.md` again and compare the JSON file.

## Interface

- [ ] **Show the top 3 predictions with confidence bars.** This item is from the original roadmap.
- [ ] **Show "not sure" for drawings that are not digits.** Use the maximum softmax probability with
  a threshold. The softmax models have a fitted temperature, so their probabilities are calibrated.
- [ ] **Check the contrast of the model 5 neuron boxes.** The light pink layer of models 1, 2, 3, 6
  and 7 is limited to 60% brightness so that white text stays readable. Model 5 draws two values in
  each box and does not have this limit.

## Performance

- [ ] **Make model 7 faster while you draw.** The forward pass and the 48 feature maps take about
  7 ms of a 12 ms frame. Write the convolution loops with `Float32Array`. Do not add WebAssembly or a
  build step.

## Tests and platforms

- [ ] **Test on phones and with touch input.** Measure the frame time on a mid-range phone.
- [ ] **Test in Firefox and Safari.** All measurements so far are from Chrome.
- [ ] **Run the Node test offline.** The test reads Math.js from `tests/.cache/`. This has no test
  without a network.

## Documentation

- [ ] **Write `training/README.md` in the style of the main README** (short sentences, one action for
  each step, one term for each thing).

## Original project

- [ ] **Follow up on the issue in the original repository**
  ([MuhammadEssa2002/neural_canvas#1](https://github.com/MuhammadEssa2002/neural_canvas/issues/1)).
  If the author wants changes, open small pull requests, for example only the bug fixes.
