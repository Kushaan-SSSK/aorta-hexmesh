"""
One scan, two surfaces: the one lofted from manual contours and a second surface of the same vessel.
Both are cut to the stretch of aorta they share, put on the same 39 x 80 grid, and written as
hexahedral wall meshes with the same node and element numbers.

Steps
 1. Manual surface from the contours (loft.py) on a fine grid (390 around x 160 along) so it can be
    sampled anywhere.
 2. Where to cut. The centreline of each surface is the line through its ring centres. The end ring
    centre of one surface is projected onto the other centreline to see which stops first at each end.
    The plane of that end ring is the cutting plane for both at that end (moved in slightly if needed so
    that every rail of both reaches it). Both end rings therefore lie in the same plane.
 3. Same grid on both. The second surface keeps its 39 points around and its own spacing pattern along
    (80 stations). Station 40 stays where it is; the stations either side are spread over what is left
    of that half. The manual surface is sampled at the same fractions (measured along each of its
    rails), with its station 40 ring in the plane of the other station 40 ring, and its 39 rails turned
    to line up with the other ones.
 4. Wall and extension: hexmesh.build_repaired (3 x 0.6 mm outward, the station-0 end extended 20 mm).
 5. Optionally the manual wall is also generated in TrueGrid from the same points and compared node by
    node and element by element; the file written then uses the TrueGrid coordinates.
 6. Checks: element volumes and Jacobians, layer thickness, what is left of the length difference,
    surface distance and wall volume ratio before and after.
"""
import os
import json
import subprocess
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
import pyvista as pv
from . import hexmesh as hm
from .landmarks import find as find_landmarks, read_contours
from .folds import folds
from .loft import loft

DENSE_C, DENSE_L = 390, 160          # fine manual grid: 10 points per rail spacing
MIN_CUT = 0.5                        # mm: a cut shorter than this is not made
MAX_MOVE = 3.0                       # mm: a repair that moves the inner surface further than this is not accepted
MAX_OFF = 20.0                       # mm: an end ring centre further than this from the other centreline is not used


def arc(c):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])


class Tube:
    """a surface grid, stations x points x 3, with its centreline"""
    def __init__(self, grid):
        self.g = grid
        self.c = grid.mean(1)
        self.s = arc(self.c)
        self.L = self.s[-1]
        self.fine_s = np.linspace(0, self.L, 4001)
        self.fine_c = PchipInterpolator(self.s, self.c)(self.fine_s)

    def project(self, p, lo=0.0, hi=None):
        """arc length of the centreline point nearest p, searched between lo and hi; and its distance"""
        hi = self.L if hi is None else hi
        m = (self.fine_s >= lo) & (self.fine_s <= hi)
        d = np.linalg.norm(self.fine_c[m] - p, axis=1)
        i = int(np.argmin(d))
        return float(self.fine_s[m][i]), float(d[i])

    def fine(self):
        """every rail on a fine grid of the centreline parameter: (4001, points, 3)"""
        if not hasattr(self, "_fine"):
            f = PchipInterpolator(self.s, self.g.reshape(len(self.s), -1))
            self._fine = f(self.fine_s).reshape(len(self.fine_s), self.g.shape[1], 3)
        return self._fine

    def end_plane(self, end):
        """plane fitted to the first (end=0) or last (end=1) ring: a point on it and its normal pointing away from the mesh"""
        ring = self.g[0] if end == 0 else self.g[-1]
        c = ring.mean(0)
        n = np.linalg.svd(ring - c)[2][2]
        inside = PchipInterpolator(self.s, self.c)(min(10.0, self.L / 4) if end == 0 else self.L - min(10.0, self.L / 4))
        return c, (n if n @ (c - inside) > 0 else -n)

    def cross(self, c, n, end):
        """where each rail meets the plane (c, n), walking in from the given end: the centreline parameter per
        rail, and how far a rail that stops before the plane falls short of it"""
        U, P = self.fine_s, self.fine()
        N = len(U)
        order = np.arange(0, N // 2) if end == 0 else np.arange(N - 1, N // 2, -1)
        d = (P[order] - c) @ n                             # (steps, rails); >= 0 is past the plane
        u = np.empty(P.shape[1])
        short = np.zeros(P.shape[1])
        self.missed = 0                                    # rails that never come back through the plane
        for r in range(P.shape[1]):
            dd = d[:, r]
            if dd[0] < 0:
                u[r], short[r] = U[order[0]], -dd[0]
                continue
            k = np.nonzero(dd < 0)[0]
            if not len(k):
                u[r] = U[order[-1]]
                self.missed += 1
                continue
            k = k[0]
            t = dd[k - 1] / (dd[k - 1] - dd[k])
            u[r] = U[order[k - 1]] + t * (U[order[k]] - U[order[k - 1]])
        return u, short

    def cross_near(self, c, n, near, window=20.0):
        """where each rail meets the plane (c, n) closest to centreline parameter `near`"""
        U, P = self.fine_s, self.fine()
        m = np.nonzero((U >= near - window) & (U <= near + window))[0]
        d = (P[m] - c) @ n
        u = np.full(P.shape[1], near)
        for r in range(P.shape[1]):
            k = np.nonzero(np.sign(d[:-1, r]) != np.sign(d[1:, r]))[0]
            if len(k):
                k = k[np.argmin(np.abs(U[m[k]] - near))]
                t = d[k, r] / (d[k, r] - d[k + 1, r])
                u[r] = U[m[k]] + t * (U[m[k + 1]] - U[m[k]])
        return u

    def resample(self, u0, ua, u1, f_lo, f_hi, by_length):
        """80 stations on every rail: station 0 at u0, station 40 at ua, station 79 at u1 (one value per rail),
        the rest at fractions f_lo / f_hi of each half, measured in the centreline parameter or, with
        by_length, along the rail itself (so points do not bunch up next to the contours)"""
        U, P = self.fine_s, self.fine()
        out = np.empty((80, P.shape[1], 3))
        at = lambda r, u: np.stack([np.interp(u, U, P[:, r, k]) for k in range(3)], axis=1)
        for r in range(P.shape[1]):
            for lo, hi, fr, sl in ((u0[r], ua[r], f_lo, slice(0, 41)), (ua[r], u1[r], f_hi, slice(40, 80))):
                if by_length:
                    u = np.linspace(lo, hi, 1200)
                    ell = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(at(r, u), axis=0), axis=1))])
                    uu = np.interp(fr * ell[-1], ell, u)
                else:
                    uu = lo + fr * (hi - lo)
                out[sl, r] = at(r, uu)
        return out

    def sample(self, s_new):
        f = PchipInterpolator(self.s, self.g.reshape(len(self.s), -1))
        return f(np.clip(s_new, 0, self.L)).reshape(len(s_new), self.g.shape[1], 3)

    def sample_by_rail_length(self, start, anchor, end, frac_lo, frac_hi):
        """Stations between start, anchor and end (centreline arc lengths), placed along every rail at the
        given fractions of that rail's own length."""
        f = PchipInterpolator(self.s, self.g.reshape(len(self.s), -1))
        out = []
        for lo, hi, frac in ((start, anchor, frac_lo), (anchor, end, frac_hi)):
            u = np.linspace(lo, hi, 1500)
            P = f(u).reshape(len(u), self.g.shape[1], 3)
            ell = np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), axis=0)])
            half = np.empty((len(frac), P.shape[1], 3))
            for r in range(P.shape[1]):
                for k in range(3):
                    half[:, r, k] = np.interp(frac * ell[-1, r], ell[:, r], P[:, r, k])
            out.append(half)
        return np.concatenate([out[0], out[1][1:]])


class TrueGridError(Exception):
    """TrueGrid did not run or wrote nothing. Not something leaving out a contour can fix."""


def no_nan(x):
    """nan and inf become None so the report is plain JSON"""
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def save_report(rec, out):
    with open(os.path.join(out, "pair_report.json"), "w") as f:
        json.dump(no_nan(rec), f, indent=1, allow_nan=False)


def cuts(a, b):
    """where tube a has to be cut so that it does not run past the ends of tube b: (start, end) arc lengths"""
    s0, d0 = a.project(b.c[0], 0, a.L / 2)
    s1, d1 = a.project(b.c[-1], a.L / 2, a.L)
    start = s0 if (s0 > MIN_CUT and d0 < MAX_OFF) else 0.0
    end = s1 if (a.L - s1 > MIN_CUT and d1 < MAX_OFF) else a.L
    return start, end, d0, d1


def pick_rails(dense, target):
    """39 of the 390 fine manual rails, evenly spaced, turned (and wound) to lie on the rails of target"""
    def winding(g):
        """+1 or -1: the way the rails run around the vessel, seen along the stations"""
        c = g.mean(1)
        t = np.gradient(c, axis=0)
        r = g - c[:, None]
        return np.sign(np.einsum("srk,sk->", np.cross(r, np.roll(r, -1, axis=1)), t))

    best = None
    want = winding(target)
    for sign in (1, -1):
        for o in range(DENSE_C):
            idx = (o + sign * (DENSE_C // hm.NR) * np.arange(hm.NR)) % DENSE_C
            if o == 0 and winding(dense[:, idx]) != want:
                break                                       # this way round would turn the elements inside out
            cost = ((dense[:, idx] - target) ** 2).sum()
            if best is None or cost < best[0]:
                best = (cost, idx)
    return dense[:, best[1]]


def surface(G):
    """closed triangulated surface of a rails x stations grid"""
    nr, ns = G.shape[:2]
    idx = np.arange(nr * ns).reshape(nr, ns)
    a, b = idx[:, :-1], idx[:, 1:]
    an, bn = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    quads = np.stack([a, an, bn, b], axis=2).reshape(-1, 4)
    cells = np.hstack([np.full((len(quads), 1), 4), quads]).ravel()
    return pv.PolyData(G.reshape(-1, 3), cells).triangulate()


def distance(P, G):
    """unsigned distance from the points P to the surface of grid G"""
    d = np.abs(pv.PolyData(P.reshape(-1, 3)).compute_implicit_distance(surface(G))["implicit_distance"])
    return dict(median=float(np.median(d)), p95=float(np.percentile(d, 95)), within_2mm=float((d < 2).mean()), max=float(d.max()))


def truegrid_wall(X, T, out_dir, name, exe):
    """The wall (part 2) generated in TrueGrid from the same points. Returns the coordinates with the
    TrueGrid ones put in, after checking that TrueGrid produced the same nodes and the same elements."""
    inner, layer = T["inner"], T["layer"]
    node_of = {}
    for i in range(1, hm.N_WALL + 1):
        node_of[(layer[i], (inner[i] - 1) % hm.NS, (inner[i] - 1) // hm.NS)] = i
    deck, kout = os.path.join(out_dir, "manual_wall.tg"), os.path.join(out_dir, "manual_wall_truegrid.k")
    if os.path.exists(kout):
        os.remove(kout)
    L = [f"title {name} manual wall, 39 x 79 x 3", "block"]

    def wrap(tokens, term=""):
        t = list(tokens)
        for i in range(0, len(t), 12):
            L.append(" ".join(t[i:i + 12]) + (" " + term if i + 12 >= len(t) and term else ""))

    ni, nj, nk = hm.NLAYER + 1, hm.NS, hm.NR + 1          # one extra plane around, on top of the first, merged below
    for n in (ni, nj, nk):
        wrap((str(i + 1) for i in range(n)), ";")
    for n in (ni, nj, nk):
        wrap(f"{i}.0" for i in range(n))
    for k in range(nk):
        for j in range(nj):
            for i in range(ni):
                p = X[node_of[(i, j, k % hm.NR)]]
                L.append(f"pb {i+1} {j+1} {k+1} {i+1} {j+1} {k+1} xyz {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    L += ["endpart", "merge", "stp 0.001", "lsdyna keyword", "mof " + os.path.basename(kout), "write", "", "end"]
    open(deck, "w").write("\n".join(L) + "\n")
    with open(deck) as fin, open(os.path.join(out_dir, "manual_wall_truegrid.log"), "w") as fout:
        try:
            subprocess.run([os.path.abspath(exe), "g=nogui"], cwd=out_dir, stdin=fin, stdout=fout, stderr=subprocess.STDOUT, timeout=300)
        except (subprocess.TimeoutExpired, OSError) as e:
            raise TrueGridError(f"TrueGrid did not finish ({type(e).__name__}); see manual_wall_truegrid.log")
    for junk in ("tsave", "tsave#", "tsave##", "tghist"):
        if os.path.exists(os.path.join(out_dir, junk)):
            os.remove(os.path.join(out_dir, junk))
    if not os.path.exists(kout):
        raise TrueGridError("TrueGrid wrote no mesh; see manual_wall_truegrid.log")
    Xt, Ht, _, ids = hm.read_k(kout, with_ids=True)
    d, j = cKDTree(X[1:hm.N_WALL + 1]).query(Xt[ids])
    ours = j + 1
    to_ours = np.zeros(len(Xt), int)
    to_ours[ids] = ours
    p2 = T["hexes"][T["hexes"][:, 1] == 2]
    same_elems = {frozenset(r) for r in to_ours[Ht[:, 2:]].tolist()} == {frozenset(r) for r in p2[:, 2:].tolist()}
    chk = dict(run=True, truegrid_nodes=int(len(ids)), truegrid_elements=int(len(Ht)), max_node_difference_mm=float(d.max()),
               one_to_one=bool(len(np.unique(ours)) == hm.N_WALL == len(ids)), same_elements=bool(same_elems))
    Xout = X.copy()
    chk["used"] = bool(chk["one_to_one"] and chk["same_elements"] and chk["max_node_difference_mm"] < 1e-3)
    if chk["used"]:
        Xout[ours] = Xt[ids]
    return Xout, chk


def mesh_checks(X, T):
    H = T["hexes"]
    v = hm.hex_volumes(X, H)
    p2 = H[:, 1] == 2
    G = X[1:hm.N_INNER + 1].reshape(hm.NR, hm.NS, 3)
    lay = T["layer"][1:hm.N_WALL + 1]
    inner = T["inner"][1:hm.N_WALL + 1]
    th = np.linalg.norm(X[1:hm.N_WALL + 1] - X[inner], axis=1)
    return dict(nodes=int(len(X) - 1), elements=int(len(H)), part2_elements=int(p2.sum()), part3_elements=int((~p2).sum()),
                negative_volume_elements=int((~(v > 0)).sum()), smallest_element_mm3=float(np.nanmin(v)) if np.isfinite(v).any() else None,
                inverted_elements=int(hm.bad_elements(X, H).sum()),
                wall_volume_part2_mm3=float(v[p2].sum()), wall_thickness_mm=float(np.median(th[lay == 3])),
                length_mm=float(arc(G.mean(0))[-1]),
                stations_where_surface_doubles_back=folds(G.transpose(1, 0, 2))[0])


def one(contours, second, out, name, T, second_solid=None, truegrid=None, leave_out=()):
    """One pair.
    contours      csv of the manual contours
    second        the second surface (40 rails x 80 stations, see hexmesh.read_surface)
    second_solid  optional: the second surface already meshed as a solid, for the wall volume before cutting
    truegrid      path of the TrueGrid executable, or None to skip that step
    leave_out     contour numbers (csoIndex) not used for the manual surface"""
    os.makedirs(out, exist_ok=True)
    all_contours = read_contours(contours)
    # a small contour drawn inside the lumen next to a normal one is not a cross-section (landmarks.py)
    landmarks = find_landmarks(all_contours)
    asked, leave_out = tuple(leave_out), tuple(leave_out) + tuple(x["contour"] for x in landmarks)
    used = contours
    if leave_out:
        lines = [l for l in open(contours).read().splitlines() if l.strip()]
        used = os.path.join(out, "_contours_used.csv")
        keep = [lines[0]] + [l for l in lines[1:] if int(float(l.replace(",", " ").split()[0])) not in leave_out]
        open(used, "w").write("\n".join(keep) + "\n")
    dense, note = loft(used, DENSE_C, DENSE_L, 4.0)
    if leave_out:
        os.remove(used)
    A0 = hm.read_surface(second)                            # rails x stations
    if not hm.wound_for(A0, T):
        A0 = A0[::-1].copy()
    a = Tube(A0.transpose(1, 0, 2))                         # stations x rails
    if np.linalg.norm(dense[0].mean(0) - a.c[0]) + np.linalg.norm(dense[-1].mean(0) - a.c[-1]) > \
       np.linalg.norm(dense[0].mean(0) - a.c[-1]) + np.linalg.norm(dense[-1].mean(0) - a.c[0]):
        dense = dense[::-1]                                 # same direction along the vessel as the second surface
    m = Tube(dense)

    # first estimate of the cuts, from the centrelines: which surface runs past the other at each end
    m_start, m_end, dm0, dm1 = cuts(m, a)
    a_start, a_end, da0, da1 = cuts(a, m)
    # One cutting plane per end, used for both. It is the plane of the end ring of the surface that stops
    # first, moved in just far enough that every rail of both reaches it.
    um, ua, moved, missed = [None, None], [None, None], [0.0, 0.0], [0, 0]
    for end, (m_cut, a_cut) in enumerate(((m_start > 0, a_start > 0), (m_end < m.L, a_end < a.L))):
        first = m if (a_cut and not m_cut) else a           # the surface that stops first at this end
        c, n = first.end_plane(end)
        shift = max(m.cross(c, n, end)[1].max(), a.cross(c, n, end)[1].max())
        if shift > 0:
            shift += 0.05
        c = c - shift * n
        um[end], ua[end], moved[end] = m.cross(c, n, end)[0], a.cross(c, n, end)[0], float(shift)
        missed[end] = int(m.missed + a.missed)
    m_start, m_end, a_start, a_end = float(um[0].mean()), float(um[1].mean()), float(ua[0].mean()), float(ua[1].mean())
    # station 40: the ring of the second surface stays where it is; the manual ring is cut by the plane of that ring
    a_anchor = float(np.clip(a.s[40], a_start + 0.2 * (a_end - a_start), a_start + 0.8 * (a_end - a_start)))
    ca = PchipInterpolator(a.s, a.c)
    m_anchor, anchor_off = m.project(ca(a_anchor), m_start, m_end)
    tang = ca(a_anchor + 1.0) - ca(a_anchor - 1.0)
    um_anchor = m.cross_near(ca(a_anchor), tang / np.linalg.norm(tang), m_anchor)
    f_lo = (a.s[:41] - a.s[0]) / (a.s[40] - a.s[0])         # the second surface's own spacing pattern
    f_hi = (a.s[40:] - a.s[40]) / (a.s[-1] - a.s[40])
    GA = a.resample(ua[0], np.full(hm.NR, a_anchor), ua[1], f_lo, f_hi, by_length=False)        # stations x 39
    GM = pick_rails(m.resample(um[0], um_anchor, um[1], f_lo, f_hi, by_length=True), GA)
    GA, GM = GA.transpose(1, 0, 2).copy(), GM.transpose(1, 0, 2).copy()     # rails x stations

    # build both walls; inverted elements are repaired the same way in both
    XA, GA, rep_a = hm.build_repaired(GA, T)
    XM, GM, rep_m = hm.build_repaired(GM, T)
    if truegrid:
        XM, tg = truegrid_wall(XM, T, out, name, truegrid)
    else:
        tg = dict(run=False)
    cm, cs = mesh_checks(XM, T), mesh_checks(XA, T)
    problems = []
    if sum(missed):
        problems.append(f"{sum(missed)} rails do not meet the cutting plane")
    for who, c in (("manual", cm), ("second", cs)):
        if c["inverted_elements"]:
            problems.append(f"{who} mesh has {c['inverted_elements']} inverted elements")
        if c["stations_where_surface_doubles_back"]:
            problems.append(f"{who} surface doubles back at stations {c['stations_where_surface_doubles_back']}")
    for who, r in (("manual", rep_m), ("second", rep_a)):
        if not r["largest_move_mm"] <= MAX_MOVE:
            problems.append(f"repair moved the {who} surface by {r['largest_move_mm']:.1f} mm")
    if tg["run"] and not tg["used"]:
        problems.append("TrueGrid wall does not match the built wall")
    # a pair that fails a check is written with NOT_READY_ in front of both names so it cannot be picked up by mistake
    pre = "NOT_READY_" if problems else ""
    for old in (f"{p}{name}.{kind}.k" for p in ("", "NOT_READY_") for kind in ("manual", "second")):
        if os.path.exists(os.path.join(out, old)):
            os.remove(os.path.join(out, old))
    hm.write(os.path.join(out, f"{pre}{name}.manual.k"), XM, T, f"{name} manual contours, cut to the shared length")
    hm.write(os.path.join(out, f"{pre}{name}.second.k"), XA, T, f"{name} second surface, cut to the shared length")

    # before: the surfaces as they were (manual on the same 39 x 80 layout, full length; the second as given)
    even = np.linspace(0, 1, 41)
    GM_full = pick_rails(m.sample_by_rail_length(0, m.L / 2, m.L, even, np.linspace(0, 1, 40)), a.sample(np.linspace(0, a.L, 80))).transpose(1, 0, 2)
    XM_full, _ = hm.build(GM_full, T)
    p2 = T["hexes"][:, 1] == 2
    vol = lambda X: float(hm.hex_volumes(X, T["hexes"])[p2].sum())
    ratio_before, original = None, None
    if second_solid:
        X0, H0, _ = hm.read_k(second_solid)
        ratio_before = vol(XM_full) / float(hm.hex_volumes(X0, H0)[H0[:, 1] == 2].sum())
        original = dict(negative_volume_elements=int((hm.hex_volumes(X0, H0) <= 0).sum()),
                        same_elements=bool(np.array_equal(H0, T["hexes"])))
    ta, tm = Tube(GA.transpose(1, 0, 2)), Tube(GM.transpose(1, 0, 2))
    left = dict(manual_past_second_start_mm=cuts(tm, ta)[0], manual_past_second_end_mm=tm.L - cuts(tm, ta)[1],
                second_past_manual_start_mm=cuts(ta, tm)[0], second_past_manual_end_mm=ta.L - cuts(ta, tm)[1])
    left_out = [dict(contour=int(k), points=int(len(all_contours[k])),
                     largest_distance_to_surface_mm=distance(all_contours[k], GM)["max"]) for k in asked]
    rec = dict(name=name, ready=not problems, problems=problems, contour_note=note, contours_left_out=left_out,
               landmark_contours_left_out=landmarks,
               cut=dict(manual_start_mm=m_start, manual_end_mm=m.L - m_end, second_start_mm=a_start, second_end_mm=a.L - a_end),
               length_before=dict(manual_mm=m.L, second_mm=a.L), length_after=dict(manual_mm=tm.L, second_mm=ta.L),
               end_ring_gap_after_mm=dict(start=float(np.linalg.norm(tm.c[0] - ta.c[0])), end=float(np.linalg.norm(tm.c[-1] - ta.c[-1]))),
               overhang_left=left, station40_offset_mm=anchor_off,
               cutting_plane_moved_in_mm=dict(start=moved[0], end=moved[1]),
               end_ring_to_other_centreline_mm=dict(second_start_to_manual=dm0, second_end_to_manual=dm1,
                                                    manual_start_to_second=da0, manual_end_to_second=da1),
               end_ring_gap_along_vessel_mm=dict(start=float(abs((tm.c[0] - ta.c[0]) @ ta.end_plane(0)[1])),
                                                 end=float(abs((tm.c[-1] - ta.c[-1]) @ ta.end_plane(1)[1]))),
               before=dict(manual_to_second=distance(GM_full, A0), second_to_manual=distance(A0, GM_full),
                           wall_volume_ratio=ratio_before),
               after=dict(manual_to_second=distance(GM, GA), second_to_manual=distance(GA, GM),
                          wall_volume_ratio=vol(XM) / vol(XA)),
               second_surface_moved_by_regridding_mm=distance(GA, A0)["max"],
               manual=cm, second=cs, truegrid_check=tg, repair=dict(manual=rep_m, second=rep_a),
               second_solid_as_given=original)
    save_report(rec, out)
    return rec


def one_with_contours(contours, second, out, name, T, **kw):
    """one(); if the manual mesh cannot be repaired, try again leaving out one contour next to the trouble.
    The three contours nearest to the inverted elements are tried one at a time and the first that gives a
    clean manual mesh is kept. The contour left out is recorded in pair_report.json."""
    def failed(r):
        return (r["manual"]["inverted_elements"] or not r["repair"]["manual"]["largest_move_mm"] <= MAX_MOVE
                or r["manual"]["stations_where_surface_doubles_back"])

    r = one(contours, second, out, name, T, **kw)
    if not failed(r):
        return r
    where = r["repair"]["manual"]["where"]
    if where is None:                 # no inverted element to point at (the surface only doubles back)
        return r
    skip = {c["contour"] for c in r["landmark_contours_left_out"]}
    cons = {k: v for k, v in read_contours(contours).items() if k not in skip}
    near = sorted(cons, key=lambda k: np.linalg.norm(cons[k].mean(0) - np.array(where)))[:3]
    tried = []
    for k in near:
        try:
            r2 = one(contours, second, out, name, T, leave_out=(k,), **kw)
        except (ValueError, RuntimeError, AssertionError, IndexError) as e:
            tried.append(dict(contour=int(k), error=repr(e)))
            continue
        if not failed(r2):
            return r2
        tried.append(dict(contour=int(k), error=""))
    r = one(contours, second, out, name, T, **kw)
    r["contours_tried_without_success"] = tried
    save_report(r, out)
    return r
