"""
One row per pair from the pair_report.json files under a folder.

    python summarize.py out            writes out/summary.csv
"""
import csv
import glob
import json
import os
import sys


def num(v, digits=2):
    return "" if v is None else f"{v:.{digits}f}"


def row(r):
    c, b, a, rep, tg = r["cut"], r["before"], r["after"], r["repair"], r["truegrid_check"]
    return {
        "name": r["name"], "ready": "yes" if r["ready"] else "no", "problems": "; ".join(r["problems"]),
        "manual_cut_at_start_mm": num(c["manual_start_mm"], 1), "manual_cut_at_end_mm": num(c["manual_end_mm"], 1),
        "second_cut_at_start_mm": num(c["second_start_mm"], 1), "second_cut_at_end_mm": num(c["second_end_mm"], 1),
        "length_manual_mm": num(r["length_after"]["manual_mm"], 1), "length_second_mm": num(r["length_after"]["second_mm"], 1),
        "median_distance_before_mm": num(b["manual_to_second"]["median"]), "median_distance_after_mm": num(a["manual_to_second"]["median"]),
        "p95_manual_to_second_before_mm": num(b["manual_to_second"]["p95"]), "p95_manual_to_second_after_mm": num(a["manual_to_second"]["p95"]),
        "p95_second_to_manual_before_mm": num(b["second_to_manual"]["p95"]), "p95_second_to_manual_after_mm": num(a["second_to_manual"]["p95"]),
        "wall_volume_ratio_before": num(b["wall_volume_ratio"], 3), "wall_volume_ratio_after": num(a["wall_volume_ratio"], 3),
        "contour_left_out": "; ".join(str(x["contour"]) for x in r["contours_left_out"]),
        "landmark_contour_not_used": "; ".join(str(x["contour"]) for x in r["landmark_contours_left_out"]),
        "manual_inverted_before_repair": rep["manual"]["bad_elements_before"], "second_inverted_before_repair": rep["second"]["bad_elements_before"],
        "manual_inverted_elements": r["manual"]["inverted_elements"], "second_inverted_elements": r["second"]["inverted_elements"],
        "manual_surface_moved_by_repair_mm": num(rep["manual"]["largest_move_mm"]), "second_surface_moved_by_repair_mm": num(rep["second"]["largest_move_mm"]),
        "second_surface_moved_by_regridding_mm": num(r["second_surface_moved_by_regridding_mm"]),
        "truegrid_max_node_difference_mm": num(tg.get("max_node_difference_mm"), 5),
        "truegrid_same_elements": tg.get("same_elements", ""),
    }


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    files = sorted(glob.glob(os.path.join(folder, "**", "pair_report.json"), recursive=True))
    if not files:
        sys.exit("no pair_report.json under " + folder)
    rows = [row(json.load(open(f))) for f in files]
    out = os.path.join(folder, "summary.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "pairs,", sum(r["ready"] == "yes" for r in rows), "ready; wrote", out)


if __name__ == "__main__":
    main()
