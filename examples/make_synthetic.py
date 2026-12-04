"""
A made-up aorta to try the code on: a tube along a candy-cane centreline.

    python examples/make_synthetic.py [folder]        default folder: examples/out

Writes contours.csv (14 hand-drawn-looking contours of 10 seed points each) and second_surface.k (the
same tube, slightly different in shape, 10 mm shorter at the root and 15 mm longer at the far end).
"""
import os
import sys
import numpy as np

UP, ARCH_R, DOWN = 50.0, 35.0, 150.0            # mm: ascending limb, arch radius, descending limb
LENGTH = UP + np.pi * ARCH_R + DOWN


def centre(s):
    """point and unit tangent of the centreline at arc length s (it carries on straight past both ends)"""
    if s < UP:
        return np.array([0.0, 0.0, s]), np.array([0.0, 0.0, 1.0])
    if s < UP + np.pi * ARCH_R:
        a = (s - UP) / ARCH_R
        return (np.array([ARCH_R * (1 - np.cos(a)), 0.0, UP + ARCH_R * np.sin(a)]),
                np.array([np.sin(a), 0.0, np.cos(a)]))
    return np.array([2 * ARCH_R, 0.0, UP - (s - UP - np.pi * ARCH_R)]), np.array([0.0, 0.0, -1.0])


def radius(s):
    """22 mm at the root down to 14 mm at the far end"""
    return 14.0 + 8.0 * (1 - np.clip(s / LENGTH, 0, 1))


def ring(s, angles, r):
    c, t = centre(s)
    e1 = np.array([0.0, 1.0, 0.0])              # the centreline lies in the x-z plane
    e2 = np.cross(t, e1)
    return c + r[:, None] * (np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(7)

    with open(os.path.join(out, "contours.csv"), "w") as f:
        f.write("csoIndex,x,y,z\n")
        for k, s in enumerate(np.linspace(0, LENGTH, 14)):
            ang = np.linspace(0, 2 * np.pi, 10, endpoint=False) + rng.uniform(-0.1, 0.1, 10)
            for x, y, z in ring(s, ang, radius(s) + rng.normal(0, 0.3, 10)):
                f.write(f"{k},{x:.6f},{y:.6f},{z:.6f}\n")

    # second surface: 40 rails x 80 stations, the last rail a copy of the first
    ang = np.linspace(0, 2 * np.pi, 39, endpoint=False)
    stations = np.linspace(10.0, LENGTH + 15.0, 80)
    G = np.empty((40, 80, 3))
    for j, s in enumerate(stations):
        r = radius(s) + 0.5 * np.sin(3 * ang + s / 25.0)
        G[:39, j] = ring(s, ang, r)
    G[39] = G[0]
    with open(os.path.join(out, "second_surface.k"), "w") as f:
        f.write("*KEYWORD\n*NODE\n")
        for i, (x, y, z) in enumerate(G.reshape(-1, 3), 1):
            f.write(f"{i:8d}{x:16.8f}{y:16.8f}{z:16.8f}\n")
        f.write("*END\n")
    print("wrote contours.csv and second_surface.k in", out)


if __name__ == "__main__":
    main()
