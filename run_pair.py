"""
Build the two meshes of one scan and write pair_report.json.

    python run_pair.py --contours contours.csv --second second_surface.k --out out/case1 --name case1
"""
import argparse
import os
import shutil
from aortamesh import hexmesh, pair


def find_truegrid(given):
    exe = given or os.environ.get("TRUEGRID_EXE") or shutil.which("tg")
    return exe if exe and os.path.exists(exe) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contours", required=True, help="csv of the manual contours (csoIndex,x,y,z)")
    ap.add_argument("--second", required=True, help="second surface, 40 rails x 80 stations, keyword file")
    ap.add_argument("--out", required=True, help="folder for the two meshes and the report")
    ap.add_argument("--name", required=True, help="name used in the file names")
    ap.add_argument("--second-solid", help="the second surface already meshed as a solid (wall volume before cutting)")
    ap.add_argument("--template", help="existing mesh whose node and element numbering should be used")
    ap.add_argument("--truegrid", help="TrueGrid executable (default: TRUEGRID_EXE, then tg on the path)")
    ap.add_argument("--no-truegrid", action="store_true", help="skip the TrueGrid wall step")
    a = ap.parse_args()

    T = hexmesh.decode_template(a.template) if a.template else hexmesh.standard_layout()
    tg = None if a.no_truegrid else find_truegrid(a.truegrid)
    if not tg and not a.no_truegrid:
        print("TrueGrid not found; writing the wall as built here, without the TrueGrid check")

    r = pair.one_with_contours(a.contours, a.second, a.out, a.name, T, second_solid=a.second_solid, truegrid=tg)
    c, b, af = r["cut"], r["before"], r["after"]
    print(f"{a.name}: cut manual {c['manual_start_mm']:.1f}+{c['manual_end_mm']:.1f} mm, second {c['second_start_mm']:.1f}+{c['second_end_mm']:.1f} mm")
    print(f"  length {r['length_after']['manual_mm']:.0f} / {r['length_after']['second_mm']:.0f} mm")
    print(f"  median distance {b['manual_to_second']['median']:.2f} -> {af['manual_to_second']['median']:.2f} mm, "
          f"95th percentile {b['manual_to_second']['p95']:.2f} -> {af['manual_to_second']['p95']:.2f} mm")
    print(f"  wall volume ratio {af['wall_volume_ratio']:.3f}")
    if r["truegrid_check"]["run"]:
        t = r["truegrid_check"]
        print(f"  TrueGrid wall: largest node difference {t['max_node_difference_mm']:.5f} mm, same elements: {t['same_elements']}")
    print("  READY" if r["ready"] else "  NOT READY: " + "; ".join(r["problems"]))


if __name__ == "__main__":
    main()
