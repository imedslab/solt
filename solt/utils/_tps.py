"""Thin-plate splines: the warps, which move a set of control points and bend everything between them smoothly."""

import numpy as np


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    """The radial basis of the thin-plate spline, ``U = r^2 log r^2``, from squared distances (0 at 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r2 > 0, r2 * np.log(r2), 0.0)


def tps_backward_map(src: np.ndarray, dst: np.ndarray, h: int, w: int, step: int = 8):
    """Maps for ``cv2.remap`` of the thin-plate spline warp, which moves the control points ``src`` to ``dst``.

    For every pixel of the output, the maps tell where in the input it comes from, so the spline goes from ``dst`` back
    to ``src`` and it is fitted there. It is smooth, so it is evaluated on an even grid, about ``step`` pixels apart
    from the first pixel to the last, and upsampled bilinearly with the corners aligned.

    Parameters
    ----------
    src : numpy.ndarray
        Control points in the input, ``(n, 2)``, x and y in pixels.
    dst : numpy.ndarray
        Where the control points go in the output, ``(n, 2)``. The points must be distinct and not all on a line.
    h : int
        Height of the image.
    w : int
        Width of the image.
    step : int
        Distance between the points of the grid, where the spline is evaluated, in pixels.

    Returns
    -------
    out : tuple of numpy.ndarray
        ``(map_x, map_y)``, both ``float32`` and ``(h, w)``.

    """
    n = len(src)
    P = np.hstack([np.ones((n, 1)), dst])
    L = np.zeros((n + 3, n + 3))
    L[:n, :n] = _tps_kernel(((dst[:, None, :] - dst[None, :, :]) ** 2).sum(-1))
    L[:n, n:], L[n:, :n] = P, P.T
    rhs = np.zeros((n + 3, 2))
    rhs[:n] = src
    coef = np.linalg.solve(L, rhs)
    nh, nw = max(2, -(-(h - 1) // step) + 1), max(2, -(-(w - 1) // step) + 1)
    xx, yy = np.meshgrid(np.linspace(0, w - 1, nw), np.linspace(0, h - 1, nh))
    pts = np.stack([xx.ravel(), yy.ravel()], 1)
    U = _tps_kernel(((pts[:, None, :] - dst[None, :, :]) ** 2).sum(-1))
    coarse = U @ coef[:n] + coef[n] + pts @ coef[n + 1 :]
    coarse = coarse.reshape(nh, nw, 2)
    # Bilinear upsampling of the coarse grid with NumPy, separably, in floating point. OpenCV 4 quantizes the positions
    # of the bilinear ``remap`` to 1/32 of a pixel of the coarse grid (up to 0.12 pixels of error for a step of 8)
    cols = _upsampling_weights(w, nw)
    rows = _upsampling_weights(h, nh)
    along_x = coarse[:, cols[0]] * (1 - cols[2])[None, :, None] + coarse[:, cols[1]] * cols[2][None, :, None]
    full = along_x[rows[0]] * (1 - rows[2])[:, None, None] + along_x[rows[1]] * rows[2][:, None, None]
    return full[..., 0].astype(np.float32), full[..., 1].astype(np.float32)


def _upsampling_weights(size, nodes):
    """For every one of ``size`` pixels, the two neighbouring nodes of a grid of ``nodes`` nodes, whose first and last
    nodes are the first and the last pixels, and the weight of the second one."""
    position = np.arange(size, dtype=np.float64) * ((nodes - 1) / max(size - 1, 1))
    first = np.minimum(np.floor(position).astype(np.int64), nodes - 2)
    return first, first + 1, position - first
