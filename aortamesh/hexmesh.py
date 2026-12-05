"""
Hexahedral wall mesh on a 39 x 80 inner-surface grid, written as an LS-DYNA keyword file.

Node numbering
  1..3120       inner surface, 39 rails x 80 stations, id = rail*80 + station + 1
  3121..12480   wall, 3 layers of 0.6 mm outward from the inner surface      (part 2, 9,243 elements)
  12481..14040  the station-0 end ring moved 20 mm in 10 steps of 2 mm       (part 3, 1,170 elements)
  *SET_SEGMENT 1  inner faces of both parts (3,471), for the pressure load

standard_layout() makes this numbering from scratch. decode_template() reads it from an existing mesh
with the same counts, for when node and element ids have to match a mesh made elsewhere.
"""
import os
import re
import numpy as np

LAYER, NLAYER, EXT_STEP, EXT_N = 0.6, 3, 2.0, 10
NR, NS = 39, 80
N_INNER = NR * NS                          # 3120
N_WALL = N_INNER * (NLAYER + 1)            # 12480, inner surface included
N_RING = NR * (NLAYER + 1)                 # 156 nodes in the station-0 ring
N_NODES = N_WALL + N_RING * EXT_N          # 14040


def read_k(path, with_ids=False):
    """nodes (row = node id, row 0 unused), solid elements (id, part, 8 nodes), segments.
    with_ids also returns the node ids that are in the file."""
    nodes, hexes, segs, sec, first, skip = {}, [], [], None, False, 0
    for line in open(path, errors="ignore"):
        t = line.strip()
        if t.startswith("*"):
            u = t.upper().split()[0]
            sec = {"*NODE": "n", "*NODES": "n", "*ELEMENT_SOLID": "h", "*SET_SEGMENT": "g", "*SET_SEGMENT_TITLE": "g"}.get(u)
            if sec is None and u.startswith(("*NODE_", "*ELEMENT_SOLID_", "*SET_SEGMENT_")):
                raise ValueError(f"{os.path.basename(path)}: {u} is not read here; use *NODE, *ELEMENT_SOLID and *SET_SEGMENT")
            first = True
            skip = 1 if u == "*SET_SEGMENT_TITLE" else 0      # the title line
            continue
        if not t or t.startswith("$"):
            continue
        if skip:
            skip -= 1
            continue
        q = t.replace(",", " ").split()
        if sec == "n" and len(q) >= 4:
            nodes[int(float(q[0]))] = [float(x) for x in q[1:4]]
        elif sec == "h" and len(q) >= 10:
            hexes.append([int(x) for x in q[:10]])
        elif sec == "g":
            if first:                      # the card with the set id
                first = False
                continue
            segs.append([int(x) for x in q[:4]])
    if not nodes:
        raise ValueError(f"{os.path.basename(path)} has no *NODE card")
    X = np.zeros((max(nodes) + 1, 3))
    for i, p in nodes.items():
        X[i] = p
    if with_ids:
        return X, np.array(hexes), np.array(segs), np.array(sorted(nodes))
    return X, np.array(hexes), np.array(segs)


def read_surface(path):
    """a surface stored as 40 rails x 80 stations with the last rail a copy of the first -> (39, 80, 3)"""
    X, _, _ = read_k(path)
    G = X[1:3201].reshape(40, 80, 3)
    assert np.abs(G[39] - G[0]).max() < 1e-6, "last rail is not a copy of the first"
    return G[:39].copy()


def standard_layout():
    """numbering, connectivity and keyword text for the mesh, with no reference file"""
    inner = np.zeros(N_NODES + 1, int)
    layer = np.zeros(N_NODES + 1, int)
    step = np.zeros(N_NODES + 1, int)

    def wall(k, r, s):
        return k * N_INNER + (r % NR) * NS + s + 1

    def ext(k, r, e):
        """step e of the extension; step 0 is the station-0 ring of the wall"""
        return wall(k, r, 0) if e == 0 else N_WALL + (e - 1) * N_RING + k * NR + (r % NR) + 1

    for k in range(NLAYER + 1):
        for r in range(NR):
            for s in range(NS):
                i = wall(k, r, s)
                inner[i], layer[i] = r * NS + s + 1, k
            for e in range(1, EXT_N + 1):
                i = ext(k, r, e)
                inner[i], layer[i], step[i] = r * NS + 1, k, e

    hexes, segs = [], []
    for k in range(NLAYER):
        for r in range(NR):
            for s in range(NS - 1):
                lo = [wall(k, r, s), wall(k, r + 1, s), wall(k, r + 1, s + 1), wall(k, r, s + 1)]
                hi = [wall(k + 1, r, s), wall(k + 1, r + 1, s), wall(k + 1, r + 1, s + 1), wall(k + 1, r, s + 1)]
                hexes.append([len(hexes) + 1, 2] + hi + lo)
                if k == 0:
                    segs.append(lo)
    for k in range(NLAYER):
        for r in range(NR):
            for e in range(1, EXT_N + 1):
                lo = [ext(k, r, e), ext(k, r + 1, e), ext(k, r + 1, e - 1), ext(k, r, e - 1)]
                hi = [ext(k + 1, r, e), ext(k + 1, r + 1, e), ext(k + 1, r + 1, e - 1), ext(k + 1, r, e - 1)]
                hexes.append([len(hexes) + 1, 3] + hi + lo)
                if k == 0:
                    segs.append(lo)
    hexes, segs = np.array(hexes), np.array(segs)

    head = ["*KEYWORD", "*TITLE", "aortic wall", "*ELEMENT_SOLID"]
    head += ["".join(f"{v:8d}" for v in h) for h in hexes]
    seg_text = ["*SET_SEGMENT", f"{1:10d}"] + ["".join(f"{v:10d}" for v in g) for g in segs]
    return dict(inner=inner, layer=layer, step=step, hexes=hexes, segs=segs,
                head="\n".join(head) + "\n", seg_text="\n".join(seg_text) + "\n")


HEX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def decode_template(path):
    """the same information as standard_layout(), worked out from an existing mesh: which inner node,
    layer and extension step every node id is. The cards before *NODE and the segment set are reused."""
    from scipy.spatial import cKDTree
    txt = open(path, errors="ignore").read().replace("\r\n", "\n")
    up = txt.upper()
    for card in ("*ELEMENT_SOLID", "*NODE", "*SET_SEGMENT", "*END"):
        if card not in up:
            raise ValueError(f"template has no {card} card")
    if not up.index("*ELEMENT_SOLID") < up.index("*NODE") < up.index("*SET_SEGMENT"):
        raise ValueError("template must have *ELEMENT_SOLID, then *NODE, then *SET_SEGMENT")
    X, H, S = read_k(path)
    n = len(X) - 1
    if n != N_NODES or len(H) != 10413:
        raise ValueError(f"template has {n} nodes and {len(H)} elements; {N_NODES} and 10413 are needed")
    inner = np.zeros(n + 1, int)
    layer = np.full(n + 1, -1)
    step = np.zeros(n + 1, int)
    inner[1:N_INNER + 1] = np.arange(1, N_INNER + 1)
    layer[1:N_INNER + 1] = 0
    # wall: follow element edges 0.6 mm long outward from the inner surface
    p2 = H[H[:, 1] == 2][:, 2:]
    adj = {}
    for a, b in HEX_EDGES:
        u, v = p2[:, a], p2[:, b]
        ok = np.abs(np.linalg.norm(X[u] - X[v], axis=1) - LAYER) < 0.03
        for x, y in zip(u[ok], v[ok]):
            adj.setdefault(int(x), set()).add(int(y))
            adj.setdefault(int(y), set()).add(int(x))
    front = list(range(1, N_INNER + 1))
    for k in range(1, NLAYER + 1):
        nxt = []
        for u in front:
            for v in adj.get(u, ()):
                if layer[v] < 0:
                    layer[v] = k
                    inner[v] = inner[u]
                    nxt.append(v)
        front = nxt
    assert (layer[1:N_WALL + 1] >= 0).all() and all((layer[1:N_WALL + 1] == k).sum() == N_INNER for k in range(4))
    # extension: each new node is a station-0 node moved s x 2 mm along one direction
    ring = np.array([i for i in range(1, N_WALL + 1) if (inner[i] - 1) % NS == 0])
    assert len(ring) == N_RING
    new = np.arange(N_WALL + 1, N_NODES + 1)
    tree = cKDTree(X[ring])
    d0, j0 = tree.query(X[new])
    first = d0 < EXT_STEP + 0.01                    # the first ring of the extension
    vec = (X[new[first]] - X[ring[j0[first]]]).mean(0)
    drag = vec / np.linalg.norm(vec)
    for tol in (0.2, 0.002):                        # second pass with the direction refined from the first
        vecs = []
        for i in new:
            best = None
            for s in range(1, EXT_N + 1):
                d, j = tree.query(X[i] - s * EXT_STEP * drag)
                if best is None or d < best[0]:
                    best = (d, j, s)
            assert best[0] < tol, (i, best)
            b = ring[best[1]]
            step[i] = best[2]
            inner[i] = inner[b]
            layer[i] = layer[b]
            vecs.append((X[i] - X[b]) / (best[2] * EXT_STEP))
        drag = np.mean(vecs, axis=0)
        drag /= np.linalg.norm(drag)
    i_no, i_sg, i_end = up.index("*NODE"), up.index("*SET_SEGMENT"), up.rindex("*END")
    return dict(inner=inner, layer=layer, step=step, hexes=H, segs=S, head=txt[:i_no], seg_text=txt[i_sg:i_end])


def vertex_normals(G):
    """unit normals at the 39 x 80 inner grid points (closed around the rails): the sum of the unit normals
    of the faces that meet at the point, pointing away from the ring centre"""
    Gn = np.roll(G, -1, axis=0)
    a = Gn[:, :-1] - G[:, :-1]
    b = G[:, 1:] - G[:, :-1]
    c = Gn[:, 1:] - G[:, 1:]
    d = Gn[:, 1:] - Gn[:, :-1]
    fn = np.cross(a, b) + np.cross(c, d)            # face between rail r, r+1 and station s, s+1
    fn /= np.linalg.norm(fn, axis=2, keepdims=True)
    N = np.zeros_like(G)
    for f in (fn, np.roll(fn, 1, axis=0)):          # faces on either side of rail r
        N[:, :-1] += f
        N[:, 1:] += f
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    out = G - G.mean(0, keepdims=True)
    if (np.einsum("rsk,rsk->rs", N, out) < 0).mean() > 0.5:
        N = -N
    return N


def end_direction(G, N):
    """unit direction of the extension: the normal of the plane fitted to the station-0 ring, pointing
    away from the mesh"""
    r0 = G[:, 0]
    v = np.linalg.svd(r0 - r0.mean(0))[2][2]
    axis = G[:, 0].mean(0) - G[:, 3].mean(0)
    return v if v @ axis > 0 else -v


def build(G, T, drag=None, N=None):
    """node coordinates (14041 x 3, row 0 unused) for inner grid G"""
    assert G.shape == (NR, NS, 3)
    if N is None:
        N = vertex_normals(G)
    if drag is None:
        drag = end_direction(G, N)
    flat, flatN = G.reshape(-1, 3), N.reshape(-1, 3)
    X = np.zeros((N_NODES + 1, 3))
    idx = T["inner"][1:] - 1
    X[1:] = flat[idx] + (T["layer"][1:] * LAYER)[:, None] * flatN[idx] + (T["step"][1:] * EXT_STEP)[:, None] * drag
    return X, drag


def wound_for(G, T):
    """True if the rails of G run around the vessel the way the element connectivity expects. If they
    run the other way every element comes out with negative volume; reverse the rail order (G[::-1])."""
    X, _ = build(G, T)
    H = T["hexes"]
    return hex_volumes(X, H)[H[:, 1] == 2].sum() > 0


def hex_volumes(X, H):
    """signed volume in LS-DYNA node order; positive for a correctly wound element"""
    P = X[H[:, 2:]]
    c = P.mean(1)
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    v = np.zeros(len(H))
    for f in faces:
        q = P[:, f]
        for i, j, k in ((0, 1, 2), (0, 2, 3)):
            v += np.einsum("ij,ij->i", q[:, i] - c, np.cross(q[:, j] - c, q[:, k] - c)) / 6.0
    return v


NATURAL = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float)


def gauss_jacobians(X, H):
    """determinant of the Jacobian at the 2 x 2 x 2 integration points of every element (elements x 8).
    These are the points a fully integrated solid is evaluated at; all must be positive."""
    P = X[H[:, 2:]]
    out = []
    for g in NATURAL / np.sqrt(3.0):
        dN = np.stack([NATURAL[:, k] * np.prod(1 + np.delete(NATURAL, k, 1) * np.delete(g, k), axis=1) / 8 for k in range(3)], axis=1)
        out.append(np.linalg.det(np.einsum("nk,enx->ekx", dN, P)))
    return np.stack(out, axis=1)


def bad_elements(X, H):
    """elements with a volume or a Jacobian at an integration point that is not positive"""
    return ~(hex_volumes(X, H) > 0) | ~(gauss_jacobians(X, H) > 0).all(1)      # written so that nan counts as bad


def _grow(mask):
    """the grid points in mask and their neighbours (closed around the rails, open along the stations)"""
    out = mask | np.roll(mask, 1, 0) | np.roll(mask, -1, 0)
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _neighbour_mean(A, ends_in_ring):
    """mean of the four grid neighbours of every point. At the two end stations: the mean of the two
    neighbours in the ring (ends_in_ring, keeps an end ring in its plane) or of the three that exist"""
    around = np.roll(A, 1, 0) + np.roll(A, -1, 0)
    out = np.empty_like(A)
    out[:, 1:-1] = (around[:, 1:-1] + A[:, :-2] + A[:, 2:]) / 4
    if ends_in_ring:
        out[:, 0], out[:, -1] = around[:, 0] / 2, around[:, -1] / 2
    else:
        out[:, 0], out[:, -1] = (around[:, 0] + A[:, 1]) / 3, (around[:, -1] + A[:, -2]) / 3
    return out


def build_repaired(G, T, normal_passes=40, surface_passes=25):
    """build(), then remove inverted elements. Where the wall has an inverted element, the directions in
    which the wall is offset are averaged with their neighbours (the inner surface does not move; the wall
    is still 1.8 mm along the offset direction). Only if that is not enough, the inner surface points
    around the bad elements are moved half way to the mean of their neighbours. Returns the nodes, the
    inner grid actually used, and a record of what was changed."""
    G = G.copy()
    G0 = G.copy()
    H = T["hexes"]
    grid_of = (T["inner"] - 1)[H[:, 2:]]                       # element -> its 8 inner grid points (flat index)
    info = dict(where=None, bad_elements_before=0, bad_elements_after=0, offset_directions_smoothed=0,
                largest_turn_deg=0.0, inner_points_moved=0, largest_move_mm=0.0, surface_passes=0)
    moved = np.zeros((NR, NS), bool)
    ever_turned, largest_turn = np.zeros((NR, NS), bool), 0.0
    for sp in range(surface_passes + 1):
        N0 = vertex_normals(G)
        N, turned = N0.copy(), np.zeros((NR, NS), bool)
        for npass in range(normal_passes + 1):
            X, drag = build(G, T, N=N)
            bad = bad_elements(X, H)
            if sp == 0 and npass == 0:
                info["bad_elements_before"] = int(bad.sum())
                if bad.any():
                    info["where"] = X[H[bad][:, 2:]].reshape(-1, 3).mean(0).tolist()
            if not bad.any() or npass == normal_passes:
                break
            hit = np.zeros(NR * NS, bool)
            hit[np.unique(grid_of[bad])] = True
            turned |= _grow(hit.reshape(NR, NS))
            mean = N + 4 * _neighbour_mean(N, False)
            mean /= np.linalg.norm(mean, axis=2, keepdims=True)
            N[turned] = mean[turned]
        if turned.any():
            ever_turned |= turned
            largest_turn = max(largest_turn, float(np.degrees(np.arccos(np.clip((N * N0).sum(2), -1, 1)))[turned].max()))
        if not bad.any() or sp == surface_passes:
            break
        hit = np.zeros(NR * NS, bool)
        hit[np.unique(grid_of[bad])] = True
        region = _grow(hit.reshape(NR, NS))
        moved |= region
        G[region] = 0.5 * G[region] + 0.5 * _neighbour_mean(G, True)[region]
        info["surface_passes"] = sp + 1
    info["bad_elements_after"] = int(bad.sum())
    info["offset_directions_smoothed"] = int(ever_turned.sum())
    info["largest_turn_deg"] = largest_turn
    info["inner_points_moved"] = int(moved.sum())
    info["largest_move_mm"] = float(np.linalg.norm(G - G0, axis=2).max())
    return X, G, info


def write(path, X, T, title):
    head = T["head"].replace("\r\n", "\n")
    m = re.search(r"\*TITLE[^\n]*\n(\$[^\n]*\n)?[^\n]*\n", head)
    if m:
        head = head[:m.start()] + "*TITLE\n" + title + "\n" + head[m.end():]
    else:
        head = re.sub(r"(?im)^(\*KEYWORD[^\n]*\n)", lambda k: k.group(1) + "*TITLE\n" + title + "\n", head, count=1)
    with open(path, "w", newline="\n") as f:
        f.write(head.replace("\r\n", "\n"))
        f.write("*NODE\n$#   nid               x               y               z      tc      rc\n")
        for i in range(1, len(X)):
            f.write(f"{i:8d}{X[i,0]:16.8f}{X[i,1]:16.8f}{X[i,2]:16.8f}       0       0\n")
        f.write(T["seg_text"].replace("\r\n", "\n"))
        f.write("*END\n")
