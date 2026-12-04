"""
Inner surface of the vessel from its contours.

Input: csv with one row per seed point (csoIndex, x, y, z), in order around each contour.
Output: a structured grid, stations along the vessel x points around x 3.

    python -m aortamesh.loft --csv contours.csv --out surface.k [--nc 80 --nl 40 --min-radius 4]

Steps: order the contours along the vessel, draw a closed smooth curve through the seed points of each,
resample every curve to the same number of points, line the curves up with each other, and join
corresponding points along the vessel.
"""
import argparse
from collections import defaultdict
import numpy as np
from scipy.interpolate import PchipInterpolator, splprep, splev


def smooth_closed(P):
    """Closed smooth curve through the seed points, the way MeVisLab draws a closed spline contour (the
    contour file stores only the seed points). Returns a dense polyline, or None if the curve bulges away
    from the seed polygon."""
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[keep[-1]]) > 1e-6:
            keep.append(i)
    S = P[keep]
    if len(S) > 1 and np.linalg.norm(S[0] - S[-1]) < 1e-6:
        S = S[:-1]
    if len(S) < 4:
        return None
    C = np.vstack([S, S[:1]])
    try:
        tck, u = splprep(C.T, s=0, per=True)
    except Exception:
        return None
    dense = []
    for i in range(len(S)):
        tt = np.linspace(u[i], u[i + 1], 40, endpoint=False)
        seg = np.array(splev(tt, tck)).T
        a, b = C[i], C[i + 1]
        chord = np.linalg.norm(b - a)
        if chord > 1e-9:
            d = (b - a) / chord
            off = seg - a
            perp = off - np.outer(off @ d, d)
            if np.linalg.norm(perp, axis=1).max() > 0.3 * chord + 0.5:      # bulge or loop
                return None
        dense.append(seg)
    return np.vstack(dense)


def resample_closed(P, m):
    """m points evenly spaced along the closed curve through P; and whether the smooth curve was used"""
    P = np.asarray(P, dtype=float)
    Q = smooth_closed(P)
    smooth = Q is not None
    if not smooth:
        Q = P
    Q = np.vstack([Q, Q[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    tot = s[-1] or 1.0
    out = []
    for t in np.linspace(0, tot, m, endpoint=False):
        i = min(max(np.searchsorted(s, t) - 1, 0), len(seg) - 1)
        f = (t - s[i]) / (seg[i] if seg[i] else 1)
        out.append(Q[i] * (1 - f) + Q[i + 1] * f)
    return np.array(out), smooth


def order_along_vessel(cents, normals):
    """Order of the contours along the vessel, and how many local corrections were made.

    The aorta arches back on itself, so contours at opposite ends are close in space but far apart along
    the vessel, and ordering by distance alone can jump across the arch. The next contour along the vessel
    lies roughly along a contour's normal, while the opposite limb lies sideways, so the cost of joining
    two contours is distance * (1 + K * sideways^2). The minimum spanning tree under that cost has no edge
    across the arch; its longest path is the vessel, and contours off that path are slotted in next to
    the one they hang from."""
    n = len(cents)
    D = np.linalg.norm(cents[:, None, :] - cents[None, :, :], axis=2)
    if n <= 2:
        order = list(range(n))
    else:
        K = 6.0
        cost = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                u = (cents[j] - cents[i]) / max(D[i, j], 1e-9)
                along = min(abs(u @ normals[i]), abs(u @ normals[j]))
                cost[i, j] = D[i, j] * (1.0 + K * (1.0 - along * along))
        # Prim's minimum spanning tree
        adj = [[] for _ in range(n)]
        in_tree = np.zeros(n, dtype=bool)
        in_tree[0] = True
        best = cost[0].copy()
        frm = np.zeros(n, dtype=int)
        for _ in range(n - 1):
            j = int(np.argmin(np.where(in_tree, np.inf, best)))
            i = int(frm[j])
            adj[i].append(j)
            adj[j].append(i)
            in_tree[j] = True
            upd = (~in_tree) & (cost[j] < best)
            best[upd] = cost[j][upd]
            frm[upd] = j

        def far(src):
            dist, prev = [-1.0] * n, [-1] * n
            dist[src] = 0.0
            stack = [src]
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if dist[v] < 0:
                        dist[v] = dist[u] + D[u, v]
                        prev[v] = u
                        stack.append(v)
            return dist, prev

        d0, _ = far(0)
        e1 = int(np.argmax(d0))
        d1, p1 = far(e1)
        e2 = int(np.argmax(d1))
        backbone = []
        cur = e2
        while cur != -1:
            backbone.append(cur)
            cur = p1[cur]
        onbb = {v: k for k, v in enumerate(backbone)}
        pos = {v: float(k) for v, k in onbb.items()}
        for h in range(n):
            if h in onbb:
                continue
            seen, stack, root = {h}, [h], None           # walk the tree towards the backbone
            while stack and root is None:
                u = stack.pop()
                for v in adj[u]:
                    if v in onbb:
                        root = v
                        break
                    if v not in seen:
                        seen.add(v)
                        stack.append(v)
            k = onbb[root]
            lo, hi = backbone[max(k - 1, 0)], backbone[min(k + 1, len(backbone) - 1)]
            tang = cents[hi] - cents[lo]
            tang = tang / max(np.linalg.norm(tang), 1e-9)
            off = (cents[h] - cents[root]) @ tang
            step = max(D[lo, hi] / 2.0, 1e-6)
            pos[h] = k + float(np.clip(off / step, -0.49, 0.49))
        order = sorted(range(n), key=lambda v: pos[v])

    # Local correction. The tree can put a contour that sits a little to one side of its neighbours
    # (common at the root, where contours are 6 to 9 mm apart) on the wrong side of the next one, and the
    # surface then doubles back. Move one contour at a time by at most 3 places wherever that shortens
    # the path through the centres. Moves are local, so this cannot create a jump across the arch.
    def path_len(o):
        return sum(D[o[i], o[i + 1]] for i in range(len(o) - 1))

    moved = 0
    improved = True
    while improved and n > 3:
        improved = False
        base = path_len(order)
        for i in range(n):
            for j in range(max(0, i - 3), min(n - 1, i + 3) + 1):
                if j == i:
                    continue
                o2 = order[:]
                o2.insert(j, o2.pop(i))
                if path_len(o2) < base - 1e-6:
                    order, improved = o2, True
                    moved += 1
                    break
            if improved:
                break
    if cents[order[0]][2] < cents[order[-1]][2]:         # always start at the higher end
        order = order[::-1]
    gaps = np.array([D[order[i], order[i + 1]] for i in range(n - 1)]) if n > 1 else np.array([0.0])
    return order, moved, gaps


def align(prev, cur):
    """cur turned, and reversed if needed, so that its points lie nearest the matching points of prev"""
    best, best_cost = cur, 1e18
    for flip in (False, True):
        c2 = cur[::-1].copy() if flip else cur
        for k in range(len(cur)):
            rolled = np.roll(c2, -k, axis=0)
            cost = np.sum((rolled - prev) ** 2)
            if cost < best_cost:
                best_cost, best = cost, rolled
    return best


def loft(csv_path, nc=80, nl=40, min_radius=4.0):
    """grid (nl stations x nc points x 3) and a one-line note on the contour order"""
    groups = defaultdict(list)
    for line in open(csv_path):
        line = line.strip()
        if not line or line[0].isalpha():
            continue
        q = line.replace(",", " ").split()
        if len(q) >= 4:
            groups[int(float(q[0]))].append([float(q[1]), float(q[2]), float(q[3])])

    rings = []
    for idx in sorted(groups):
        P = np.array(groups[idx])
        if len(P) < 5:
            continue
        c = P.mean(0)
        if np.linalg.norm(P - c, axis=1).mean() < min_radius:
            continue
        rings.append((c, P))
    if len(rings) < 3:
        raise ValueError(f"{len(rings)} usable contours in {csv_path}; at least 3 are needed")

    cents = np.array([c for c, _ in rings])
    normals = np.array([np.linalg.svd(P - c, full_matrices=False)[2][2] for c, P in rings])
    order, moved, gaps = order_along_vessel(cents, normals)
    note = f"{len(rings)} of {len(groups)} contours used, {moved} moved in the order, largest gap {gaps.max():.1f} mm (median {np.median(gaps):.1f})"
    if gaps.max() > 4 * np.median(gaps):
        note += "; WARNING: one gap is more than 4 times the median, the order may be wrong"
    rings = [rings[i] for i in order]

    raw = [resample_closed(P, nc)[0] for _, P in rings]
    for k in range(1, len(raw)):
        raw[k] = align(raw[k - 1], raw[k])
    raw = np.array(raw)                                  # contours x nc x 3

    # along the vessel: parameter = distance along the contour centres, shape-preserving interpolation
    # (it cannot overshoot between contours), no extrapolation
    rc = raw.mean(1)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rc, axis=0), axis=1))])
    t = t / t[-1]
    keep = [0]
    for i in range(1, len(t)):
        if t[i] > t[keep[-1]] + 1e-9:
            keep.append(i)
    tk, teven = t[keep], np.linspace(0, 1, nl)
    grid = np.zeros((nl, nc, 3))
    for c in range(nc):
        rail = raw[keep][:, c, :]
        try:
            for d in range(3):
                grid[:, c, d] = PchipInterpolator(tk, rail[:, d], extrapolate=False)(teven)
        except Exception:
            for j, tt in enumerate(teven):
                i = min(max(np.searchsorted(tk, tt) - 1, 0), len(tk) - 2)
                f = (tt - tk[i]) / ((tk[i + 1] - tk[i]) or 1)
                grid[j, c] = rail[i] * (1 - f) + rail[i + 1] * f
    if np.isnan(grid).any():                             # can happen exactly at the two ends
        for c in range(nc):
            for d in range(3):
                col = grid[:, c, d]
                bad = np.isnan(col)
                if bad.any():
                    col[bad] = np.interp(teven[bad], tk, raw[keep][:, c, d])
    return grid, note


def write_shell(path, grid):
    nl, nc = grid.shape[:2]
    with open(path, "w") as f:
        f.write("*KEYWORD\n*NODE\n")
        for i, (x, y, z) in enumerate(grid.reshape(-1, 3), 1):
            f.write(f"{i},{x:.6e},{y:.6e},{z:.6e}\n")
        f.write("*ELEMENT_SHELL\n")
        eid = 1
        for k in range(nl - 1):
            for c in range(nc):                          # closed around: the last point joins the first
                n1, n2 = k * nc + c + 1, k * nc + (c + 1) % nc + 1
                f.write(f"{eid},1,{n1},{n2},{n2 + nc},{n1 + nc}\n")
                eid += 1
        f.write("*END\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nc", type=int, default=80, help="points around the vessel")
    ap.add_argument("--nl", type=int, default=40, help="stations along the vessel")
    ap.add_argument("--min-radius", type=float, default=4.0, help="contours with a smaller mean radius are left out")
    a = ap.parse_args()
    grid, note = loft(a.csv, a.nc, a.nl, a.min_radius)
    write_shell(a.out, grid)
    print(note)
    print(f"wrote {a.out}: {a.nl} x {a.nc} points")


if __name__ == "__main__":
    main()
