"""Strokes -> 28x28 model input, exactly as strokesToInput() in drawingboard/drawingboard.js.

Two versions with the same math:
  strokes_to_input(strokes)            NumPy, one drawing (used for test fixtures)
  segments_to_input(seg, mask)         JAX, a batch of drawings as padded segment arrays (training)

A drawing is fitted (stroke included) into a 20x20 box, drawn with a round pen of fixed width,
then shifted so its center of mass is at the middle of the grid, as far as the drawing stays inside
the grid. A pixel's value is
clip(width/2 + 0.5 - d, 0, 1), where d is the distance from the pixel center to the nearest segment.
"""

import numpy as np

M = 28
TARGET = 20.0
WIDTH = 2.4


def strokes_to_segments(strokes):
    """[[(x, y), ...], ...] -> (S, 4) array of segments x0, y0, x1, y1. A one-point stroke is a zero-length segment."""
    segs = []
    for st in strokes:
        st = [tuple(map(float, p)) for p in st]
        if len(st) == 1:
            segs.append(st[0] + st[0])
        segs.extend(st[i - 1] + st[i] for i in range(1, len(st)))
    return np.array(segs, dtype=np.float64).reshape(-1, 4)


def _render_np(seg, s, dx, dy, width):
    x0, y0, x1, y1 = (seg[:, i] * s + (dx if i % 2 == 0 else dy) for i in range(4))
    py, px = np.mgrid[:M, :M] + 0.5
    px, py = px.reshape(-1, 1), py.reshape(-1, 1)
    vx, vy = x1 - x0, y1 - y0
    L = vx * vx + vy * vy
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(L > 0, np.clip(((px - x0) * vx + (py - y0) * vy) / L, 0, 1), 0.0)
    d2 = ((x0 + t * vx - px) ** 2 + (y0 + t * vy - py) ** 2).min(axis=1)
    return np.clip(width / 2 + 0.5 - np.sqrt(d2), 0, 1).reshape(M, M)


def strokes_to_input(strokes, target=TARGET, width=WIDTH):
    """NumPy port of strokesToInput(). Returns (28, 28) float64 in [0, 1]."""
    seg = strokes_to_segments(strokes)
    if not len(seg):
        return np.zeros((M, M))
    xs, ys = seg[:, [0, 2]], seg[:, [1, 3]]
    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    s = (target - width) / span if span > 0 else 1.0
    ox = M / 2 - s * (xs.min() + xs.max()) / 2
    oy = M / 2 - s * (ys.min() + ys.max()) / 2
    img = _render_np(seg, s, ox, oy, width)
    t = img.sum()
    if t > 0:
        cy, cx = np.mgrid[:M, :M] + 0.5
        pad = width / 2 + 0.5   # the pen's reach beyond a point, falloff included
        dx = min(max(M / 2 - (img * cx).sum() / t, pad - (s * xs.min() + ox)), M - pad - (s * xs.max() + ox))
        dy = min(max(M / 2 - (img * cy).sum() / t, pad - (s * ys.min() + oy)), M - pad - (s * ys.max() + oy))
        img = _render_np(seg, s, ox + dx, oy + dy, width)
    return img


def segments_to_input(seg, mask, target=TARGET, width=WIDTH):
    """JAX, batched. seg: (B, S, 4) segments, mask: (B, S) bool for real segments. Returns (B, 28, 28)."""
    import jax.numpy as jnp

    big = 1e9
    xs = jnp.concatenate([seg[..., 0], seg[..., 2]], -1)
    ys = jnp.concatenate([seg[..., 1], seg[..., 3]], -1)
    m2 = jnp.concatenate([mask, mask], -1)
    minx, maxx = jnp.where(m2, xs, big).min(-1), jnp.where(m2, xs, -big).max(-1)
    miny, maxy = jnp.where(m2, ys, big).min(-1), jnp.where(m2, ys, -big).max(-1)
    span = jnp.maximum(maxx - minx, maxy - miny)
    s = jnp.where(span > 0, (target - width) / jnp.where(span > 0, span, 1.0), 1.0)
    ox = M / 2 - s * (minx + maxx) / 2
    oy = M / 2 - s * (miny + maxy) / 2
    gy, gx = jnp.mgrid[:M, :M] + 0.5
    gx, gy = gx.reshape(1, -1, 1), gy.reshape(1, -1, 1)

    def render(dx, dy):
        x0 = seg[..., 0][:, None, :] * s[:, None, None] + dx[:, None, None]
        y0 = seg[..., 1][:, None, :] * s[:, None, None] + dy[:, None, None]
        x1 = seg[..., 2][:, None, :] * s[:, None, None] + dx[:, None, None]
        y1 = seg[..., 3][:, None, :] * s[:, None, None] + dy[:, None, None]
        vx, vy = x1 - x0, y1 - y0
        L = vx * vx + vy * vy
        t = jnp.where(L > 0, jnp.clip(((gx - x0) * vx + (gy - y0) * vy) / jnp.where(L > 0, L, 1.0), 0, 1), 0.0)
        d2 = (x0 + t * vx - gx) ** 2 + (y0 + t * vy - gy) ** 2
        d2 = jnp.where(mask[:, None, :], d2, big).min(-1)
        return jnp.clip(width / 2 + 0.5 - jnp.sqrt(d2), 0, 1).reshape(-1, M, M)

    img = render(ox, oy)
    tot = img.sum((1, 2))
    safe = jnp.where(tot > 0, tot, 1.0)
    cx = (img * gx.reshape(1, M, M)).sum((1, 2)) / safe
    cy = (img * gy.reshape(1, M, M)).sum((1, 2)) / safe
    pad = width / 2 + 0.5   # keep the drawing inside the grid, as strokes_to_input() does
    dx = jnp.clip(M / 2 - cx, pad - (s * minx + ox), M - pad - (s * maxx + ox))
    dy = jnp.clip(M / 2 - cy, pad - (s * miny + oy), M - pad - (s * maxy + oy))
    return render(ox + jnp.where(tot > 0, dx, 0), oy + jnp.where(tot > 0, dy, 0))


def render_npz(z, name, batch=2048):
    """Draw a saved segment set (z[name + "_seg"], z[name + "_mask"]) with segments_to_input, in batches.
    Returns (N, 28, 28) float32."""
    import jax.numpy as jnp

    seg, mask = z[f"{name}_seg"], z[f"{name}_mask"]
    return np.concatenate([np.asarray(segments_to_input(jnp.asarray(seg[i:i + batch]), jnp.asarray(mask[i:i + batch])))
                           for i in range(0, len(seg), batch)])
