"""Check for a surface that doubles back on itself along the vessel (contours joined out of order)."""
import numpy as np


def folds(G):
    """G: rings x points x 3. For every ring, how far each rail turns between the step into the ring and
    the step out of it. On a sound surface rails bend by a few degrees, up to about 60 in the arch. A ring
    where more than a quarter of the rails turn by more than 120 degrees is a fold.
    Returns the rings where the surface doubles back and the largest share of rails turning that far."""
    step = np.diff(G, axis=0)
    a, b = step[:-1], step[1:]
    cosang = (a * b).sum(2) / np.maximum(np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2), 1e-12)
    share = (cosang < np.cos(np.radians(120))).mean(1)
    return [int(i) + 1 for i in np.nonzero(share > 0.25)[0]], float(share.max())
