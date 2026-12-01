"""Conservative one-to-one plate/vehicle matching for one frame.

The module only associates *detected* plate boxes. It does not read, infer or
synthesize license-plate text, and it never matches a plate to two vehicles.
"""
from __future__ import annotations

import math
from typing import Sequence


Box = tuple[float, float, float, float]
Plate = tuple[float, float, float, float, float]


def _valid(box: Sequence[float]) -> bool:
    return (len(box) >= 4 and all(math.isfinite(float(v)) for v in box[:4])
            and box[2] > box[0] and box[3] > box[1])


def _ioa(box: Box, container: Box) -> float:
    ix1 = max(float(box[0]), float(container[0])); iy1 = max(float(box[1]), float(container[1]))
    ix2 = min(float(box[2]), float(container[2])); iy2 = min(float(box[3]), float(container[3]))
    inter = max(0., ix2-ix1) * max(0., iy2-iy1)
    return inter / max((box[2]-box[0]) * (box[3]-box[1]), 1.)


def match_plates_to_vehicles(
    vehicles: Sequence[Box], plates: Sequence[Plate], *, min_inside: float = 0.72,
    ambiguity_margin: float = 0.035,
) -> dict[int, Plate]:
    """Return {vehicle_index: plate_box}, at most one distinct plate per vehicle.

    Ambiguous plates equally likely to belong to two overlapping vehicle boxes
    are left unassigned, rather than labeling an unrelated vehicle. Each plate
    candidate may be used only once; duplicated plate boxes are suppressed.
    """
    usable_vehicles = [i for i, v in enumerate(vehicles) if _valid(v)]
    ranked: list[tuple[float, int, int]] = []
    for j, plate in enumerate(plates):
        if not _valid(plate) or len(plate) < 5:
            continue
        confidence = float(plate[4])
        if not math.isfinite(confidence) or confidence <= 0:
            continue
        px = (plate[0] + plate[2]) * 0.5
        py = (plate[1] + plate[3]) * 0.5
        options = []
        for i in usable_vehicles:
            vx1, vy1, vx2, vy2 = vehicles[i]
            if not (vx1 <= px <= vx2 and vy1 <= py <= vy2):
                continue
            inside = _ioa(plate[:4], vehicles[i])
            if inside < min_inside:
                continue
            vw, vh = vx2-vx1, vy2-vy1
            y_position = (py - vy1) / max(vh, 1.0)
            # Position is a weak hint, not proof: motorcycle plates may be high.
            geometry = 0.12 * min(y_position, 1.0) + 0.18 * inside
            ratio = (plate[2]-plate[0]) / max(vw, 1.0)
            # Avoid assigning tiny plate to the wide overlapping background car.
            width_fit = 0.05 * min(ratio / 0.2, 1.0)
            options.append((confidence * 0.65 + geometry + width_fit, i))
        options.sort(reverse=True)
        if not options:
            continue
        if len(options) > 1 and options[0][0] - options[1][0] <= ambiguity_margin:
            continue
        ranked.append((options[0][0], options[0][1], j))
    ranked.sort(reverse=True)
    assigned: dict[int, Plate] = {}
    used_plate_boxes: list[Plate] = []
    for _, i, j in ranked:
        if i in assigned:
            continue
        plate = plates[j]
        if any(_ioa(plate[:4], p[:4]) >= 0.84 or _ioa(p[:4], plate[:4]) >= 0.84
               for p in used_plate_boxes):
            continue
        assigned[i] = plate
        used_plate_boxes.append(plate)
    return assigned
