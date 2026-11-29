// Shared math and drawing helpers for the models. Load before the model files.

function softmax(z) {
    const maxZ = math.max(z);
    const expZ = math.map(math.subtract(z, maxZ), v => Math.exp(v));
    return math.divide(expZ, math.sum(expZ));
}

// VALID convolution, stride 1.
// x: [H][W] (1 channel) or [H][W][Cin];  K: math.js matrix [kh][kw][Cin][F];  b: [F]
function conv2d(x, K, b) {
    const k = K.toArray();
    const bias = math.flatten(b).toArray();
    const kh = k.length, kw = k[0].length, Cin = k[0][0].length, F = bias.length;
    const multi = Array.isArray(x[0][0]);      // true when x is [H][W][C]
    const H = x.length - kh + 1;
    const W = x[0].length - kw + 1;

    const out = [];
    for (let i = 0; i < H; i++) {
        const row = [];
        for (let j = 0; j < W; j++) {
            const pix = new Array(F);
            for (let f = 0; f < F; f++) {
                let s = bias[f];
                for (let di = 0; di < kh; di++)
                    for (let dj = 0; dj < kw; dj++)
                        for (let c = 0; c < Cin; c++) {
                            const v = multi ? x[i + di][j + dj][c] : x[i + di][j + dj];
                            s += v * k[di][dj][c][f];
                        }
                pix[f] = s;
            }
            row.push(pix);
        }
        out.push(row);
    }
    return out;
}

function maxPool(a, size = 2) {
    const H = Math.floor(a.length / size);
    const W = Math.floor(a[0].length / size);
    const F = a[0][0].length;

    const out = [];
    for (let i = 0; i < H; i++) {
        const row = [];
        for (let j = 0; j < W; j++) {
            const pix = new Array(F);
            for (let f = 0; f < F; f++) {
                let m = -Infinity;
                for (let di = 0; di < size; di++)
                    for (let dj = 0; dj < size; dj++)
                        m = Math.max(m, a[i * size + di][j * size + dj][f]);
                pix[f] = m;
            }
            row.push(pix);
        }
        out.push(row);
    }
    return out;
}

// [H][W][C] -> column vector (H*W*C, 1) in height, width, channel order (as trained in JAX)
function flattenHWC(a) {
    const flat = [];
    for (const row of a)
        for (const pix of row)
            for (const v of pix) flat.push(v);
    return math.reshape(math.matrix(flat), [flat.length, 1]);
}

// Pick channel f from [H][W][F] and scale it to 0..1 for display.
// signed: zero maps to 0.5, so negative values show darker and positive brighter.
function featureMap(A, f, signed = false) {
    const m = A.map(row => row.map(pix => pix[f]));

    if (signed) {
        let maxAbs = 0;
        for (const row of m) for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v));
        return maxAbs > 0
            ? m.map(row => row.map(v => 0.5 + v / (2 * maxAbs)))
            : m.map(row => row.map(() => 0.5));
    }

    let max = 0;
    for (const row of m) for (const v of row) max = Math.max(max, v);
    return max > 0 ? m.map(row => row.map(v => v / max)) : m;
}

// Grayscale grid that shows one feature map. Cells are pixels of a small image,
// so a whole map is one image() call instead of rows * cols rect() calls.
class MatrixBoard {
    constructor({ x, y, rows, cols, cellSize }) {
        this.x = x;
        this.y = y;
        this.rows = rows;
        this.cols = cols;
        this.cellSize = cellSize;
        this.img = null;
    }

    clear() {
        this.setMatrix(null);
    }

    // m: [rows][cols] values in 0..1, or null for a blank (black) map
    setMatrix(m) {
        if (!this.img) this.img = createImage(this.cols, this.rows);
        this.img.loadPixels();
        const px = this.img.pixels;
        for (let r = 0; r < this.rows; r++) {
            for (let c = 0; c < this.cols; c++) {
                const v = m ? Math.round(constrain(m[r][c], 0, 1) * 255) : 0;
                const i = 4 * (r * this.cols + c);
                px[i] = px[i + 1] = px[i + 2] = v;
                px[i + 3] = 255;
            }
        }
        this.img.updatePixels();
    }

    draw() {
        if (!this.img) this.clear();
        push();
        noSmooth();
        image(this.img, this.x, this.y, this.cols * this.cellSize, this.rows * this.cellSize);
        pop();
    }
}
