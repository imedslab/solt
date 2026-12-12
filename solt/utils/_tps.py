"""Thin-plate splines: the warps, which move a set of control points and bend everything between them smoothly."""

import cv2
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
    coarse = (U @ coef[:n] + coef[n] + pts @ coef[n + 1 :]).astype(np.float32)
    # The position of every output pixel on the coarse grid, and then bilinear interpolation there
    cx, cy = np.meshgrid(
        np.arange(w, dtype=np.float32) * ((nw - 1) / max(w - 1, 1)),
        np.arange(h, dtype=np.float32) * ((nh - 1) / max(h - 1, 1)),
    )
    return tuple(
        cv2.remap(coarse[:, c].reshape(nh, nw), cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for c in range(2)
    )
