"""Shared tabletop sampling around a fixed receiver."""

import numpy as np
from transforms3d.quaternions import quat2mat

from src.data_collect.layout_generator import LayoutGenerator, find_record, in_annulus


def _footprint(record, kind="Rigid", *, around_root=False):
    """Offset, axes and half extents of the flat asset's projected bounding box."""
    meta = LayoutGenerator._metadata(record["category"], record["category_idx"], kind)
    vertices = np.asarray(meta["geometry"]["aligned_bbox"]["vertices"]) * record["scale"]
    rotation = quat2mat(record["default_ori"])
    if around_root:
        # Match the YAML's root sampling, including the knife's asymmetric
        # handle and the small resting tilt of the scissors and paper ball.
        direction = rotation[:2, np.argmin(np.abs(rotation[2]))]
        x, y = direction / np.linalg.norm(direction)
        axes = np.array([[x, -y], [y, x]])
        half = np.abs(vertices @ rotation[:2].T @ axes).max(axis=0)
        return np.zeros(2), axes, half
    # The compass is lying on its side. Its local Z axis is horizontal.
    horizontal = np.abs(rotation[2]) < 1e-6
    if horizontal.sum() != 2:
        raise ValueError(f"{record['label']} must lie flat on the table")
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    return rotation[:2] @ center, rotation[:2, horizontal], np.ptp(vertices, axis=0)[horizontal] / 2


def _separated(a, b, delta, clearance):
    """Require a gap on at least one separating axis of the two rectangles."""
    _, axes_a, half_a = a
    _, axes_b, half_b = b
    axes = np.column_stack((axes_a, axes_b))
    span = np.abs(axes.T @ axes_a) @ half_a + np.abs(axes.T @ axes_b) @ half_b
    return np.any(np.abs(delta @ axes) >= span + clearance, axis=-1)


def scatter(layout, target, placed, area, clearance, rng, *, receiver_label="power_strip", min_spacing=0.09,
            uniform_origins=False, blocked=None, grid_step=None, pair_spacing=None, annulus=None,
            attempts=1, approach_clear=None):
    """Draw all movable centers in the same box, leaving the receiver fixed."""
    (bounds,) = area
    items = [find_record(layout, target), *((kind, rec) for _, kind, rec in placed)]
    boxes = [_footprint(rec, kind, around_root=uniform_origins) for kind, rec in items]
    receiver_kind, fixed_record = find_record(layout, receiver_label)
    receiver = _footprint(fixed_record, receiver_kind)
    fixed = fixed_record["default_pos"][:2] + receiver[0]

    uniform = uniform_origins or receiver_label in ("power_strip", "child")
    if pair_spacing:
        labels = [rec["label"] for _, rec in items]
        min_spacing = np.array([[pair_spacing.get(frozenset((a, b)), min_spacing) for a in labels]
                                for b in labels])
        np.fill_diagonal(min_spacing, 0)
        uniform = True

    def clear(i, j, delta):
        # Only the first item is picked. Express the obstacle relative to it.
        if i and j:
            return True
        return approach_clear(target, items[i or j][1]["label"], delta if j == 0 else -delta)

    for _ in range(12 if blocked else attempts):
        args = boxes, bounds, receiver, fixed, clearance, min_spacing, rng
        centers = (_uniform_centers(*args, grid_step=grid_step, annulus=annulus,
                                    pair_clear=clear if approach_clear else None)
                   if uniform else _sequential_centers(*args))
        if centers is None:
            if attempts > 1:
                continue
            return False
        if not blocked or not any(blocked(rec["label"], centers[i]) for i, (_, rec) in enumerate(items)):
            break
    else:
        return False
    # LayoutGenerator has already placed the fluid in world coordinates.
    # Move its particle origin with the vessel, preserving any local offset.
    old_xy = np.asarray(items[0][1]["default_pos"][:2])
    for i, (_, rec) in enumerate(items):
        rec["default_pos"][:2] = (centers[i] - boxes[i][0]).tolist()
    shift = items[0][1]["default_pos"][:2] - old_xy
    for records in (layout.get("Fluid") or {}).values():
        for fluid in records:
            if fluid.get("relative_plane") == target:
                fluid["default_pos"][:2] = (fluid["default_pos"][:2] + shift).tolist()
    for _, kind, rec in placed:
        layout[kind].setdefault(rec["category"], []).append(rec)
    return True


def _uniform_centers(boxes, bounds, receiver, fixed, clearance, min_spacing, rng, *, grid_step=None, annulus=None,
                     pair_clear=None):
    """Match uniform draws one-to-one so edge candidates cannot be reused more often."""
    from scipy.optimize import linear_sum_assignment

    xmin, xmax, ymin, ymax = bounds
    centers = {}
    count = 0
    order = rng.permutation(len(boxes))
    spacing = np.broadcast_to(min_spacing, (len(boxes), len(boxes)))
    # Match the pair needing the most space first, randomizing ties. This
    # keeps the bottle from always getting the last remaining edge position.
    for i in sorted(order, key=lambda k: -spacing[k].max()):
        xy = rng.uniform([xmin, ymin], [xmax, ymax], (64, 2))
        if grid_step:
            # Quantize before testing clearances. Every label uses the same grid.
            low = np.ceil(np.array([xmin, ymin]) / grid_step)
            high = np.floor(np.array([xmax, ymax]) / grid_step)
            xy = np.clip(np.rint(xy / grid_step), low, high) * grid_step
        if annulus is not None:
            xy = xy[in_annulus(xy[:, 0], xy[:, 1], annulus)]
        xy = xy[_separated(boxes[i], receiver, xy - fixed, clearance)]
        if centers:
            # Each row is a partial layout, each column a new candidate.
            valid = np.ones((count, len(xy)), dtype=bool)
            for j, other in centers.items():
                delta = xy[None] - other[:, None]
                valid &= _separated(boxes[i], boxes[j], delta, clearance)
                valid &= np.linalg.norm(delta, axis=-1) >= spacing[i, j]
                if pair_clear:
                    valid &= pair_clear(i, j, delta)
            rows, cols = linear_sum_assignment(~valid)
            keep = valid[rows, cols]
            centers = {j: item[rows[keep]] for j, item in centers.items()}
            xy = xy[cols[keep]]
        count = len(xy)
        if not count:
            return None
        centers[i] = xy

    k = rng.integers(count)
    return {i: xy[k] for i, xy in centers.items()}


def _sequential_centers(boxes, bounds, receiver, fixed, clearance, min_spacing, rng):
    xmin, xmax, ymin, ymax = bounds
    # Random priority avoids always giving the target the first unrestricted
    # draw. Retry the entire set if later objects cannot fit around that draw.
    for _ in range(8):
        centers = {}
        for i in rng.permutation(len(boxes)):
            xy = rng.uniform([xmin, ymin], [xmax, ymax], (64, 2))
            valid = _separated(boxes[i], receiver, xy - fixed, clearance)
            for j, other in centers.items():
                delta = xy - other
                valid &= _separated(boxes[i], boxes[j], delta, clearance)
                # Leave room for the open jaws around any of the items.
                valid &= np.linalg.norm(delta, axis=1) >= min_spacing
            if not valid.any():
                break
            centers[i] = xy[valid.argmax()]
        else:
            return centers
    return None
