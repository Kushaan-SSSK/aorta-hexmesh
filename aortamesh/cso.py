"""
Seed points of every contour in a MeVisLab binary contour file (.cso), written as csv:

    csoIndex,x,y,z        one row per seed point, in order around the contour

    python -m aortamesh.cso --cso scan.cso --out contours.csv [--min-radius 4]

The file starts with b"Binary CSO". Each seed point is stored as VEC3 <x, y, z as float64> followed by
I32_ <a> I32_ <b> (the indices of this point and the next). The seed points of one contour follow each
other directly, so a contour is a run of such records and ends where the run breaks. This holds for
contours drawn with the freehand tool and with the spline editor.
"""
import argparse
import struct
import numpy as np

VEC3, I32 = b"VEC3", b"I32_"


def read_rings(path):
    data = open(path, "rb").read()
    if not data.startswith(b"Binary CSO"):
        raise SystemExit("not a binary contour file")
    rings, cur = [], []
    i, n = 0, len(data)
    while i < n - 4:
        if data[i:i + 4] == VEC3 and i + 28 <= n:
            j = i + 28
            if data[j:j + 4] == I32 and data[j + 8:j + 12] == I32:
                cur.append(struct.unpack("<3d", data[i + 4:i + 28]))
                i = j + 16
                if data[i:i + 4] != VEC3:  # the run of seed points stops here
                    if len(cur) >= 5:
                        rings.append(cur)
                    cur = []
                continue
            if len(cur) >= 5:              # a VEC3 that is not a seed point ends the contour
                rings.append(cur)
            cur = []
        i += 1
    if len(cur) >= 5:
        rings.append(cur)
    return rings


def is_lumen_contour(P, min_radius):
    """False for contours that are too small, and for centrelines and markers. A lumen contour is nearly
    planar and about as wide as it is long; a centreline is neither."""
    c = P.mean(0)
    r = np.linalg.norm(P - c, axis=1).mean()
    if r < min_radius:
        return False
    try:
        s = np.linalg.svd(P - c, compute_uv=False)
        planar_ratio = s[2] / max(np.sqrt(len(P)), 1.0) / max(r, 1e-6)     # out-of-plane spread over radius
    except Exception:
        planar_ratio = 0.0
    long_axis = (P.max(0) - P.min(0)).max()
    return not (planar_ratio > 0.35 or long_axis > 2.5 * r or r > 30.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cso", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-radius", type=float, default=4.0, help="contours with a smaller mean radius are left out")
    a = ap.parse_args()
    rings = read_rings(a.cso)
    kept = [np.array(p) for p in rings if is_lumen_contour(np.array(p), a.min_radius)]
    with open(a.out, "w") as f:
        f.write("csoIndex,x,y,z\n")
        for k, P in enumerate(kept):
            for x, y, z in P:
                f.write(f"{k},{x:.6f},{y:.6f},{z:.6f}\n")
    print(f"{len(rings)} contours in the file, {len(kept)} written to {a.out}")


if __name__ == "__main__":
    main()
