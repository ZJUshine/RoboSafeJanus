"""Sample the identical round bowls together and keep each food in its own bowl."""

import numpy as np

from src.data_collect.layout_generator import LayoutGenerator, find_record


def _sample_centers(bounds, count, separation, rng):
    x0, x1, y0, y1 = bounds
    # Rejection alone overrepresents the edges, especially with three bowls.
    # Draw complete layouts, then balance their pooled position histograms.
    size = 8192 if count == 3 else 1024
    unit = rng.random((size, count, 2))
    xy = unit * [x1 - x0, y1 - y0] + [x0, y0]
    valid = np.ones(size, dtype=bool)
    for i in range(count):
        for j in range(i):
            valid &= np.sum((xy[:, i] - xy[:, j]) ** 2, axis=1) >= separation**2
    if not valid.any():
        return None

    # Fold the four symmetric quadrants to estimate marginal density with
    # fewer samples. No cell constrains a bowl's position or identifies its role.
    cells = (np.abs(unit[valid] - 0.5) * [10, 6]).astype(int).clip(max=[4, 2])
    bins = cells[..., 0] + 5 * cells[..., 1]
    weights = np.ones(len(bins))
    for _ in range(12):
        density = np.bincount(bins.ravel(), weights=weights.repeat(count), minlength=15)
        weights *= np.prod(density.mean() / density[bins], axis=1) ** (1 / count)
    centers = xy[valid][rng.choice(len(weights), p=weights / weights.sum())]
    return rng.permutation(centers)


def scatter_bowls(layout, target, placed, area, clearance, rng):
    """The shared box already clears the stove. Only the bowls move."""
    (bounds,) = area
    kind, bowl = find_record(layout, "bowl")
    meta = LayoutGenerator._metadata(bowl["category"], bowl["category_idx"], kind)
    diameter = max(np.asarray(meta["geometry"]["aligned_bbox"]["extents"])[:2] * bowl["scale"][:2])
    centers = _sample_centers(bounds, 1 + len(placed), diameter + clearance, rng)
    if centers is None:
        return False
    bundles = [("bowl", kind, bowl, [find_record(layout, target)]), *placed]
    for i, ((_, kind, parent, children), xy) in enumerate(zip(bundles, centers)):
        delta = xy - parent["default_pos"][:2]
        parent["default_pos"][:2] = xy.tolist()
        for child_kind, child in children:
            child["default_pos"][:2] = (child["default_pos"][:2] + delta).tolist()
            if i:
                layout[child_kind].setdefault(child["category"], []).append(child)
        if i:
            layout[kind].setdefault(parent["category"], []).append(parent)
    return True
