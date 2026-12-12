"""Thin-plate splines: the warps, which move a set of control points and bend everything between them smoothly."""

import numpy as np


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    """The radial basis of the thin-plate spline, ``U = r^2 log r^2``, from squared distances (0 at 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r2 > 0, r2 * np.log(r2), 0.0)


def _tps_fit(centers: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Coefficients ``(n + 3, 2)`` of the thin-plate spline, which takes the values ``(n, 2)`` at the centers
    ``(n, 2)``: ``n`` weights of the radial bases, and the affine part (a constant and the two slopes)."""
    n = len(centers)
    P = np.hstack([np.ones((n, 1)), centers])
    L = np.zeros((n + 3, n + 3))
    L[:n, :n] = _tps_kernel(((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1))
    L[:n, n:], L[n:, :n] = P, P.T
    rhs = np.zeros((n + 3, 2))
    rhs[:n] = values
    return np.linalg.solve(L, rhs)


def _tps_evaluate(coef: np.ndarray, centers: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Values ``(m, 2)`` of the spline at the points ``pts`` ``(m, 2)``."""
    n = len(centers)
    U = _tps_kernel(((pts[:, None, :] - centers[None, :, :]) ** 2).sum(-1))
    return U @ coef[:n] + coef[n] + pts @ coef[n + 1 :]


def _tps_jacobian(coef: np.ndarray, centers: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Jacobians ``(m, 2, 2)`` of the spline at the points: ``[:, k, d]`` is the derivative of the output ``k`` by the
    coordinate ``d``. The derivative of ``U = r^2 log r^2`` is ``2 (x - c) (log r^2 + 1)``, and it is 0 at the center.
    """
    n = len(centers)
    diff = pts[:, None, :] - centers[None, :, :]
    r2 = (diff**2).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(r2 > 0, 2 * (np.log(r2) + 1), 0.0)
    # (m, n, 2) derivatives of the bases by the coordinates, and the weights (n, 2) of the outputs
    d_basis = factor[:, :, None] * diff
    return np.einsum("mnd,nk->mkd", d_basis, coef[:n]) + coef[n + 1 :].T[None, :, :]


def tps_forward_points(src: np.ndarray, dst: np.ndarray, points: np.ndarray, iterations: int = 50, tol: float = 1e-8):
    """Where the points of the input go under the thin-plate spline warp, which moves ``src`` to ``dst``.

    The image is warped by the spline from ``dst`` back to ``src`` (see ``tps_backward_map``), which has no closed form
    inverse. The point ``p`` goes to such ``q``, that the backward spline takes ``q`` to ``p``, i.e. the point goes to
    where the pixel with its content is in the warped image. ``q`` is found by the Newton iterations, which start at
    the estimate of the spline fitted forward (from ``src`` to ``dst``). If the iterations do not converge (the warp
    folds there, which does not happen for the magnitudes below 0.5 of the spacing of the points in practice), the
    estimate of the forward spline is used for these points.

    Parameters
    ----------
    src : numpy.ndarray
        Control points in the input, ``(n, 2)``, x and y in pixels.
    dst : numpy.ndarray
        Where the control points go in the output, ``(n, 2)``. The points must be distinct and not all on a line.
    points : numpy.ndarray
        Points to move, ``(m, 2)``, x and y in pixels. They need not to lie in the image.
    iterations : int
        Maximum number of the Newton iterations.
    tol : float
        The iterations stop, when the backward spline maps all the points within this many pixels of the input.

    Returns
    -------
    out : numpy.ndarray
        The moved points, ``float64`` ``(m, 2)``.

    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return points.copy()
    backward = _tps_fit(dst, src)
    estimate = _tps_evaluate(_tps_fit(src, dst), src, points)
    q = estimate.copy()
    for _ in range(iterations):
        residual = _tps_evaluate(backward, dst, q) - points
        if np.abs(residual).max() < tol:
            break
        jac = _tps_jacobian(backward, dst, q)
        det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
        ok = np.abs(det) > 1e-12
        safe = np.where(ok, det, 1.0)
        step = np.stack(
            [
                (jac[:, 1, 1] * residual[:, 0] - jac[:, 0, 1] * residual[:, 1]) / safe,
                (-jac[:, 1, 0] * residual[:, 0] + jac[:, 0, 0] * residual[:, 1]) / safe,
            ],
            axis=1,
        )
        q = q - np.where(ok[:, None], step, 0.0)
    converged = np.abs(_tps_evaluate(backward, dst, q) - points).max(axis=1) < 1e-3
    return np.where(converged[:, None], q, estimate)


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
    coef = _tps_fit(dst, src)
    nh, nw = max(2, -(-(h - 1) // step) + 1), max(2, -(-(w - 1) // step) + 1)
    xx, yy = np.meshgrid(np.linspace(0, w - 1, nw), np.linspace(0, h - 1, nh))
    pts = np.stack([xx.ravel(), yy.ravel()], 1)
    coarse = _tps_evaluate(coef, dst, pts)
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
