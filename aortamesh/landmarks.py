"""
Small contours that are not cross-sections of the aorta.

Some contour files have one small contour (5 to 8 points, 4 to 9 mm radius) drawn inside the lumen next
to a normal contour. If it is lofted with the others the surface pinches down to it. A contour is taken
to be such a landmark if

    its radius is under 9 mm,
    its radius is under 0.6 of the radius of the nearest other contour, and
    its centre lies inside that contour (closer to its centre than its radius).
"""
import csv
import numpy as np

MAX_RADIUS = 9.0
MAX_RATIO = 0.6


def read_contours(path):
    """contour number -> its points (n x 3)"""
    by = {}
    for row in csv.DictReader(open(path)):
        by.setdefault(int(float(row["csoIndex"])), []).append([float(row[k]) for k in "xyz"])
    return {k: np.array(v) for k, v in by.items()}


def find(contours):
    keys = sorted(contours)
    cen = np.array([contours[k].mean(0) for k in keys])
    rad = np.array([np.linalg.norm(contours[k] - contours[k].mean(0), axis=1).mean() for k in keys])
    big = rad >= MAX_RADIUS
    found = []
    for i, k in enumerate(keys):
        if rad[i] >= MAX_RADIUS or not big.any():
            continue
        d = np.where(big, np.linalg.norm(cen - cen[i], axis=1), np.inf)      # nearest contour of normal size
        j = int(d.argmin())
        if rad[i] < MAX_RATIO * rad[j] and d[j] < rad[j]:
            found.append(dict(contour=int(k), points=int(len(contours[k])), radius_mm=round(float(rad[i]), 2),
                              centre=[round(float(x), 2) for x in cen[i]], nearest_contour=int(keys[j]),
                              nearest_contour_radius_mm=round(float(rad[j]), 2), centre_distance_mm=round(float(d[j]), 2)))
    return found
