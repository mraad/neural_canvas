class DrawingBoard {
  constructor({ x = 0, y = 0, size = 280, brush = 20, radius = 20 } = {}) {
    this.x = x;               // top-left, design coordinates
    this.y = y;
    this.size = size;         // on-screen size; internal buffer is always 280x280
    this.brush = brush;       // brush diameter in internal (280) pixels
    this.radius = radius;     // corner radius in internal pixels

    this.RES = 280;
    this.MODEL = 28;
    this.TARGET = 20;         // the digit, stroke included, fits a 20x20 box (as in MNIST)
    this.STROKE = 2.4;        // stroke width in model (28x28) pixels; tuned to MNIST's typical width
    this.cellSize = size / this.MODEL;   // size of one of the 28x28 input cells on screen

    // pixelDensity(1) so pixel reads are 1:1 even when the sketch uses devicePixelRatio
    this.pg = createGraphics(this.RES, this.RES);
    this.pg.pixelDensity(1);

    this._cells = this._buildCells();
    this.clear();             // sets strokes (polylines in internal pixels, the source of the model input) and the input cache
  }

  // ---------- pointer handling ----------

  contains(mx, my) {
    return mx >= this.x && mx <= this.x + this.size && my >= this.y && my <= this.y + this.size;
  }

  _toLocal(mx, my) {
    const k = this.RES / this.size;
    return { x: (mx - this.x) * k, y: (my - this.y) * k };
  }

  mousePressed(mx, my) {
    if (!this.contains(mx, my)) return;
    this.drawing = true;
    this.last = this._toLocal(mx, my);
    this.pg.noStroke();
    this.pg.fill(255);
    this.pg.circle(this.last.x, this.last.y, this.brush);
    this.strokes.push([this.last]);
    this._mat = null;
  }

  mouseDragged(mx, my) {
    if (!this.drawing) return;
    const p = this._toLocal(mx, my);
    this.pg.stroke(255);
    this.pg.strokeWeight(this.brush);
    this.pg.strokeCap(ROUND);
    this.pg.line(this.last.x, this.last.y, p.x, p.y);
    this.last = p;
    // Keep a point only once the pen has moved 2 internal pixels: every kept point is a segment the
    // rasterizer checks for each of the 784 pixels, and closer points do not change the shape.
    const st = this.strokes[this.strokes.length - 1], q = st[st.length - 1];
    if ((p.x - q.x) ** 2 + (p.y - q.y) ** 2 >= 4) {
      st.push(p);
      this._mat = null;
    }
  }

  mouseReleased() {
    if (this.drawing) {   // end the stroke exactly where the pen lifted
      const st = this.strokes[this.strokes.length - 1];
      if (st[st.length - 1] !== this.last) { st.push(this.last); this._mat = null; }
    }
    this.drawing = false;
    this.last = null;
  }

  clear() {
    this.pg.background(0);
    this._mat = null;         // input cache; null means "rebuild from the strokes"
    this.drawing = false;
    this.last = null;
    this.strokes = [];
  }

  // ---------- model input ----------

  // math.js column matrix (784 x 1) with values in [0, 1], row-major pixel order.
  // It is rebuilt only when the drawing changes, so calling it every frame is cheap.
  getInputVector() {
    if (!this._mat) this._mat = math.matrix(strokesToInput(this.strokes, this.TARGET, this.STROKE).map((v) => [v]));
    return this._mat;
  }

  // Centers of the 28x28 input cells in design coordinates, in the same order as the vector.
  // Each entry is {x, y}.
  getCellPositions() {
    return this._cells;
  }

  _buildCells() {
    const cells = [];
    for (let r = 0; r < this.MODEL; r++) {
      for (let c = 0; c < this.MODEL; c++) {
        cells.push({ x: this.x + (c + 0.5) * this.cellSize, y: this.y + (r + 0.5) * this.cellSize });
      }
    }
    return cells;
  }

  // ---------- rendering ----------

  draw() {
    push();
    const ctx = drawingContext;
    const r = this.radius * (this.size / this.RES);

    ctx.save();
    ctx.beginPath();
    ctx.roundRect(this.x, this.y, this.size, this.size, r);
    ctx.clip();
    image(this.pg, this.x, this.y, this.size, this.size);
    ctx.restore();

    noFill();
    stroke(48);
    strokeWeight(1);
    rect(this.x, this.y, this.size, this.size, r);
    pop();
  }
}

// MNIST-style preprocessing, done on the stroke geometry rather than on the on-screen pixels:
// scale the drawing so it fits a target x target box (stroke included), draw it with the same
// stroke width whatever size it was drawn at, then shift it so its center of mass sits in the
// middle of the 28x28 grid, as far as the drawing stays inside the grid (a top-heavy 7 would
// otherwise lose the end of its tail). strokes: [[{x, y}, ...], ...]. Returns 784 values in [0, 1], row-major.
// training/strokes.py is a line-for-line port; tests/forward.test.mjs checks that they agree.
function strokesToInput(strokes, target = 20, width = 2.4) {
  const M = 28, out = new Array(M * M).fill(0);
  const pts = strokes.flat();
  if (!pts.length) return out;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of pts) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  }
  const span = Math.max(maxX - minX, maxY - minY);
  const s = span > 0 ? (target - width) / span : 1;
  const ox = M / 2 - s * (minX + maxX) / 2, oy = M / 2 - s * (minY + maxY) / 2;

  // Pen as a round brush: a pixel's value falls from 1 to 0 over the last pixel of the stroke edge.
  const render = (dx, dy) => {
    const segs = [];
    for (const st of strokes) {
      const q = st.map((p) => [p.x * s + dx, p.y * s + dy]);
      if (q.length === 1) segs.push([q[0], q[0]]);
      for (let i = 1; i < q.length; i++) segs.push([q[i - 1], q[i]]);
    }
    for (let r = 0; r < M; r++) {
      for (let c = 0; c < M; c++) {
        const px = c + 0.5, py = r + 0.5;
        let d2 = Infinity;
        for (const [[x0, y0], [x1, y1]] of segs) {
          const vx = x1 - x0, vy = y1 - y0, L = vx * vx + vy * vy;
          const t = L > 0 ? Math.min(1, Math.max(0, ((px - x0) * vx + (py - y0) * vy) / L)) : 0;
          const ex = x0 + t * vx - px, ey = y0 + t * vy - py;
          d2 = Math.min(d2, ex * ex + ey * ey);
        }
        out[r * M + c] = Math.min(1, Math.max(0, width / 2 + 0.5 - Math.sqrt(d2)));
      }
    }
  };

  render(ox, oy);
  let t = 0, cx = 0, cy = 0;
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < M; c++) {
      const v = out[r * M + c];
      t += v; cx += v * (c + 0.5); cy += v * (r + 0.5);
    }
  }
  if (t > 0) {
    const pad = width / 2 + 0.5;   // the pen's reach beyond a point, falloff included
    const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
    const dx = clamp(M / 2 - cx / t, pad - (s * minX + ox), M - pad - (s * maxX + ox));
    const dy = clamp(M / 2 - cy / t, pad - (s * minY + oy), M - pad - (s * maxY + oy));
    render(ox + dx, oy + dy);
  }
  return out;
}
