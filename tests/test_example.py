import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aortamesh import hexmesh


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def test_standard_layout_on_a_straight_tube():
    T = hexmesh.standard_layout()
    ang = np.linspace(0, 2 * np.pi, hexmesh.NR, endpoint=False)
    G = np.empty((hexmesh.NR, hexmesh.NS, 3))
    G[..., 0] = 15 * np.cos(ang)[:, None]
    G[..., 1] = 15 * np.sin(ang)[:, None]
    G[..., 2] = np.linspace(0, 200, hexmesh.NS)[None, :]
    if not hexmesh.wound_for(G, T):
        G = G[::-1].copy()
    X, _ = hexmesh.build(G, T)
    H = T["hexes"]
    assert len(X) - 1 == 14040 and len(H) == 10413 and len(T["segs"]) == 3471
    assert (H[:, 1] == 2).sum() == 9243 and (H[:, 1] == 3).sum() == 1170
    assert not hexmesh.bad_elements(X, H).any()
    # the segment normals point into the lumen
    P = X[T["segs"]]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 3] - P[:, 0])
    c = P.mean(1)
    assert ((n[:, :2] * c[:, :2]).sum(1) < 0).all()


def test_synthetic_pair(tmp_path):
    out = str(tmp_path)
    run("examples/make_synthetic.py", out)
    run("run_pair.py", "--contours", os.path.join(out, "contours.csv"), "--second", os.path.join(out, "second_surface.k"),
        "--out", out, "--name", "example", "--no-truegrid")
    report = json.load(open(os.path.join(out, "pair_report.json")))
    assert report["ready"], report["problems"]
    # both end rings lie in the same planes; the centreline of the lofted surface is a little shorter
    # through the arch because it is interpolated between 14 contours
    gap = report["end_ring_gap_along_vessel_mm"]
    assert gap["start"] < 0.5 and gap["end"] < 0.5
    assert abs(report["length_after"]["manual_mm"] - report["length_after"]["second_mm"]) < 2.0
    assert report["after"]["manual_to_second"]["median"] < 1.0
    T = hexmesh.standard_layout()
    for kind in ("manual", "second"):
        X, H, S = hexmesh.read_k(os.path.join(out, f"example.{kind}.k"))
        assert len(X) - 1 == 14040 and len(H) == 10413 and len(S) == 3471
        assert np.array_equal(H, T["hexes"]) and np.array_equal(S, T["segs"])
        assert not hexmesh.bad_elements(X, H).any()
