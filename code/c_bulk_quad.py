"""Vectorized tanh-sinh quadrature on the real line with breakpoints (used for c_bulk numerical checks)."""
import numpy as np


def ts_nodes(n=40, hstep=None):
    hstep = hstep or 3.2 / n
    k = np.arange(-n, n + 1) * hstep
    x = np.tanh(0.5 * np.pi * np.sinh(k))              # in (-1,1)
    w = hstep * 0.5 * np.pi * np.cosh(k) / np.cosh(0.5 * np.pi * np.sinh(k)) ** 2
    m = np.abs(x) < 1 - 1e-15
    return x[m], w[m]


def line_rule(breaks, n=40):
    """nodes/weights covering R, with segments between sorted breakpoints and mapped tails.
    breaks: array (..., K) of breakpoints per outer point. Returns x (..., M), w (..., M)."""
    breaks = np.sort(np.atleast_2d(breaks), axis=-1)
    x0, w0 = ts_nodes(n)
    t = 0.5 * (x0 + 1); wt = 0.5 * w0                    # (0,1)
    keep = (t > 1e-12) & (t < 1 - 1e-12); t = t[keep]; wt = wt[keep]
    xs, ws = [], []
    # left tail: x = b0 - u/(1-u), u in (0,1)
    b0 = breaks[..., :1]; bK = breaks[..., -1:]
    xs.append(b0 - t / (1 - t)); ws.append(np.broadcast_to(wt / (1 - t) ** 2, xs[-1].shape))
    for j in range(breaks.shape[-1] - 1):
        lo, hi = breaks[..., j:j + 1], breaks[..., j + 1:j + 2]
        xs.append(lo + (hi - lo) * t); ws.append((hi - lo) * wt)
    xs.append(bK + t / (1 - t)); ws.append(np.broadcast_to(wt / (1 - t) ** 2, xs[-1].shape))
    return np.concatenate(xs, -1), np.concatenate(ws, -1)
