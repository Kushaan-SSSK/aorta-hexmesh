# aorta-hexmesh

Code I wrote to turn manual contours of the thoracic aorta into a structured hexahedral wall mesh for
LS-DYNA, and to compare that mesh with a second surface of the same scan (for example one from an
automated segmentation).

## What it does

1. Reads the seed points of each contour from a MeVisLab contour file (`aortamesh/cso.py`).
2. Orders the contours along the vessel and lofts them into an inner surface (`aortamesh/loft.py`).
   A small contour drawn inside the lumen below the root is left out (`aortamesh/landmarks.py`).
3. Cuts the manual surface and the second surface to the length they share and puts both on the same
   grid, 39 points around and 80 stations along (`aortamesh/pair.py`).
4. Builds the wall on each: three layers of 0.6 mm, plus a 20 mm extension at the root end. Elements
   with a volume or Jacobian that is not positive are repaired, first by smoothing the direction the
   wall is offset in, then if needed by smoothing the inner surface locally (`aortamesh/hexmesh.py`).
5. Writes both meshes with the same node and element numbers (14,040 nodes, 10,413 elements, one
   segment set on the inner surface) and a `pair_report.json` with the cuts, the repairs, the distance
   between the two inner surfaces and the ratio of wall volumes.

The wall of the manual mesh can also be generated in TrueGrid from the same points. The script writes
the TrueGrid input, runs it, and checks the result node by node against the wall built in Python.

## What you need

Python 3.11 or newer with numpy, scipy and pyvista (`pip install -r requirements.txt`).

TrueGrid is only needed for the TrueGrid wall step. I used version 4.0.2. Point `TRUEGRID_EXE` at the
executable, or pass `--truegrid`, or skip the step with `--no-truegrid`. MeVisLab is only needed to
draw the contours.

## Try it

    python examples/make_synthetic.py
    python run_pair.py --contours examples/out/contours.csv --second examples/out/second_surface.k --out examples/out --name example --no-truegrid
    python summarize.py examples/out

The example is a made-up tube, not a patient. `pytest` runs the same example and checks the mesh.

For a real scan, convert the contour file first:

    python -m aortamesh.cso --cso scan.cso --out contours.csv

The second surface is a keyword file with 3,200 nodes: 40 lines along the vessel with 80 points each,
the last line a copy of the first. If the node and element numbers have to match a mesh made elsewhere
with the same counts, pass that mesh with `--template`.

## Output

In the output folder: `<name>.manual.k` and `<name>.second.k` (nodes, solid elements in parts 2 and 3,
segment set 1), `pair_report.json`, and with TrueGrid the input and log of that run. A pair that fails
a check is written with `NOT_READY_` in front of both file names. The mesh files hold geometry only;
parts, sections, material, boundary conditions and loads belong in your own LS-DYNA deck.

## Not included

TrueGrid itself, MeVisLab networks, LS-DYNA decks and material models, and any patient data.

## Licence

Not chosen yet.

Kushaan Sharma
