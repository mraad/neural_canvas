// Runs the board's stroke rasterizer and each model's forward() from the browser code and compares
// them with tests/fixtures.json (written by tests/make_fixtures.py from NumPy ports).
// Run from the repo root:  node tests/forward.test.mjs
// Uses the same Math.js file as index.html: downloaded once into tests/.cache/ (named by its SRI hash,
// so a version change downloads again), and its hash is checked on every run.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import vm from "node:vm";

const read = (p) => readFileSync(new URL(`../${p}`, import.meta.url), "utf8");

const html = read("index.html");
const [, mathUrl, mathSri] = html.match(/<script src="(https:[^"]*mathjs[^"]*)"\s+integrity="([^"]+)"/);
const cached = new URL(`./.cache/mathjs-${mathSri.replace(/[^A-Za-z0-9]/g, "")}.js`, import.meta.url);
const hashOf = (src) => "sha384-" + createHash("sha384").update(src).digest("base64");
let mathSrc;
try {
  mathSrc = readFileSync(cached, "utf8");
} catch {
  const res = await fetch(mathUrl);
  if (!res.ok) throw new Error(`Math.js download failed: HTTP ${res.status}`);
  mathSrc = await res.text();
  if (hashOf(mathSrc) === mathSri) {   // cache only a verified file, so a bad download is not kept
    mkdirSync(new URL("./.cache/", import.meta.url), { recursive: true });
    writeFileSync(cached, mathSrc);
  }
}
if (hashOf(mathSrc) !== mathSri) throw new Error(`Math.js hash mismatch: ${hashOf(mathSrc)} != ${mathSri}`);

// Only what the model constructors and forward() touch; drawing code is never called.
const ctx = vm.createContext({ color: () => ({}), console });
vm.runInContext(mathSrc, ctx);
const files = ["drawingboard/drawingboard.js", "models/nn.js", "models/model_1/model_1.js",
  "models/model_3/model_3.js", "models/model_5/model_5.js", "models/model_6/model_6.js",
  "models/model_7/model_7.js"];
for (const f of files) vm.runInContext(read(f), ctx, { filename: f });

const json = (n) => JSON.parse(read(`models/model_${n}/mnist_model_${n}.json`));
const mods = vm.runInContext(`(w) => ({
  1: new Model_1(w[1], { softmax: false }), 2: new Model_1(w[2], { softmax: true }), 3: new Model_3(w[3], {}), 4: new Model_3(w[4], {}),
  5: new Model_5(w[5]), 6: new Model_6(w[6]), 7: new Model_7(w[7]),
})`, ctx)(Object.fromEntries([1, 2, 3, 4, 5, 6, 7].map((n) => [n, json(n)])));

const fx = JSON.parse(read("tests/fixtures.json"));
const col = (x) => ctx.math.matrix(x.map((v) => [v]));
const TOL = 1e-9;
let failed = 0;
const check = (name, got, want) => {
  const err = Math.max(...want.map((w, i) => Math.abs(w - got[i])));
  const ok = got.length === want.length && err < TOL;
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name} (max abs error ${err.toExponential(1)})`);
};

// The board's stroke rasterizer must match training/strokes.py, which renders the training data.
const strokesToInput = vm.runInContext("strokesToInput", ctx);
fx.strokes.forEach(({ strokes, expected }, i) => check(`strokes ${i} -> 28x28 input`, strokesToInput(strokes), expected));

for (const n of ["1", "2", "3", "4", "6", "7"]) {
  fx.inputs.forEach((x, i) => check(`model ${n} input ${i}`, mods[n].forward(col(x)), fx.expected[n][i]));
}
for (const { pair: [a, b], dist } of fx.expected["5"]) {
  check(`model 5 pair ${a},${b}`, [mods[5].forward(col(fx.inputs[a]), col(fx.inputs[b]))], [dist]);
}

if (failed) {
  console.log(`${failed} check(s) failed`);
  process.exit(1);
}
console.log("all checks passed");
