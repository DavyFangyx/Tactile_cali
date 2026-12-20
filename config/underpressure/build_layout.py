#!/usr/bin/env python3
"""Build UnderPressure sensor metadata; no tactile operators are implemented.

Build with the project's torch/numpy environment. Render with --render-only
in an environment containing numpy/matplotlib. See README.md in this folder.
"""
import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def polygon_centroid(points):
    nxt = np.roll(points, -1, axis=0)
    cross = points[:, 0] * nxt[:, 1] - nxt[:, 0] * points[:, 1]
    if abs(cross.sum()) < 1e-10:
        raise ValueError("Degenerate source polygon")
    return ((points + nxt) * cross[:, None]).sum(axis=0) / (3 * cross.sum())


def vertex_edge_distance(points, boundary):
    edges = np.roll(boundary, -1, axis=0) - boundary
    delta = points[:, None, :] - boundary[None, :, :]
    denom = np.maximum((edges * edges).sum(axis=1), 1e-30)
    t = np.clip((delta * edges[None, :, :]).sum(axis=2) / denom, 0, 1)
    closest = boundary[None, :, :] + t[:, :, None] * edges[None, :, :]
    return float(np.linalg.norm(points[:, None, :] - closest, axis=2).min())


def source_constants():
    path = ROOT / "third_party/UnderPressure/data.py"
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "Forces")
    wanted = {"CELL_AREAS", "FRONT_CELLS", "BACK_CELLS"}
    constants = {}
    for node in cls.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    constants[target.id] = ast.literal_eval(node.value)
    assert set(constants) == wanted
    return constants


def build(gap_fraction):
    import torch

    source = ROOT / "third_party/UnderPressure"
    outline = torch.load(source / "geo_insoles.pth", map_location="cpu",
                         weights_only=True).numpy().astype(float)
    polygons = [p.numpy().astype(float) for p in torch.load(
        source / "geo_insole_cells.pth", map_location="cpu", weights_only=True)]
    constants = source_constants()
    assert len(polygons) == 16
    lo, hi = outline.min(axis=0), outline.max(axis=0)

    # Source y grows toward the heel. Export AP toward the toe, and the
    # horizontal coordinate as seen in the user's left/right insole figure.
    def xy(points, side):
        result = (points - lo) / (hi - lo)
        result[:, 1] = 1 - result[:, 1]
        if side == "right":
            result[:, 0] = 1 - result[:, 0]
        return result

    centers = np.stack([polygon_centroid(p) for p in polygons])
    centers_xy = np.stack([xy(centers, side) for side in ("left", "right")])
    coords = centers_xy[..., [1, 0]][:, None, :, :]  # [foot,1,cell,AP/ML]
    gap = np.zeros((16, 16))
    for i in range(16):
        for j in range(i):
            # Original template has separate, non-overlapping cell polygons.
            gap[i, j] = gap[j, i] = min(
                vertex_edge_distance(polygons[i], polygons[j]),
                vertex_edge_distance(polygons[j], polygons[i])) / (hi[1] - lo[1])
    adjacency = (gap <= gap_fraction) & ~np.eye(16, dtype=bool)
    regions = {
        "heel": constants["BACK_CELLS"],
        "midfoot": sorted(set(range(16)) - set(constants["BACK_CELLS"])
                          - set(constants["FRONT_CELLS"])),
        "forefoot": constants["FRONT_CELLS"],
    }
    region_ids = np.empty(16, dtype=int)
    for rid, cells in enumerate(regions.values()):
        region_ids[cells] = rid

    # Check all existing processed records, without loading pressure arrays.
    processed = ROOT / "data/underpressure/processed_v1"
    subjects, checked = {}, 0
    with (processed / "index.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["status"].lower().startswith("ok"):
                continue
            path = processed / row["subject"] / (row["sequence"] + ".npz")
            with np.load(path, allow_pickle=False) as data:
                size = int(data["insole_size"])
                assert size == int(row["insole_size"])
                np.testing.assert_allclose(data["cell_areas"],
                                           constants["CELL_AREAS"][size], rtol=1e-6)
            if row["subject"] in subjects:
                assert subjects[row["subject"]] == size
            subjects[row["subject"]] = size
            checked += 1

    areas = {str(size): values for size, values in constants["CELL_AREAS"].items()}
    cells = []
    for i in range(16):
        region = next(name for name, ids in regions.items() if i in ids)
        cells.append({
            "cell_index": i, "cell_id": i + 1, "region": region,
            "left_xy": centers_xy[0, i].tolist(),
            "right_xy": centers_xy[1, i].tolist(),
            "neighbors": np.flatnonzero(adjacency[i]).tolist(),
            "left_polygon_xy": xy(polygons[i], "left").tolist(),
            "right_polygon_xy": xy(polygons[i], "right").tolist(),
        })
    layout = {
        "version": 1,
        "dataset": "UnderPressure",
        "status": "template_geometry_with_explicit_size_and_adjacency_approximations",
        "sources": {
            "cell_polygons": "third_party/UnderPressure/geo_insole_cells.pth",
            "outline": "third_party/UnderPressure/geo_insoles.pth",
            "areas_and_front_back_groups": "third_party/UnderPressure/data.py:Forces",
            "mirror_rule": "third_party/UnderPressure/visualization.py:Insole.__init_geometry__",
            "figure": "user attachment 2b815bcba82d74390de8d2c629c93562.png",
            "figure_file": "config/underpressure/reference_figure.png",
            "figure_role": "Confirm numbering, toe/heel orientation, regions and reflected feet; coordinates come from source polygons, not pixel tracing.",
        },
        "indexing": {
            "foot_order": ["left", "right"], "grid_shape": [1, 16],
            "cell_index": "0..15; pressure[..., cell_index]",
            "cell_id": "1..16; labels in the supplied figure",
            "mirror_cell_indices": list(range(16)),
            "mirror_note": "Same cell index on both feet. Reflect geometry, do not reverse channel order.",
        },
        "coordinates": {
            "status": "derived_from_official_visualization_template",
            "unit": "normalized_0_1",
            "center_method": "polygon area centroid, not arithmetic mean of vertices",
            "xy_order": ["horizontal", "AP"],
            "axis_note": "AP=0 heel, AP=1 toe. Horizontal grows left-to-right within each displayed foot; it does not mean positive-medial on both feet.",
            "normalization": "Use common source outline bounding box for all cells; AP=1-(source_y-ymin)/(ymax-ymin); left horizontal=(source_x-xmin)/(xmax-xmin); right horizontal=1-left horizontal.",
            "source_outline_bounds": [lo.tolist(), hi.tolist()],
            "source_coordinate_unit": "unspecified_template_units",
            "same_template_for_sizes": [4, 6],
            "size_assumption": "Reuse relative positions and topology for sizes 4 and 6. This is not a claim of identical measured geometry or exact uniform scaling.",
            "coords_order": ["AP", "ML"],
            "coords_shape": [2, 1, 16, 2],
            "coords": coords.tolist(),
        },
        "regions": {"names": list(regions), "cells": list(regions.values()),
                    "note": "Heel 1-4; midfoot 5-8; forefoot 9-16. Forefoot includes the toe cells 14-16, rather than meaning toes only."},
        "cell_area": {
            "status": "available", "unit": "cm^2", "by_insole_size": areas,
            "rule": "Prefer each processed record's cell_areas; table reproduces official per-size values. Do not derive physical area from the normalized drawing.",
        },
        "adjacency": {
            "status": "approximate", "method": "polygon_boundary_proximity",
            "gap_normalization": "Euclidean boundary distance in source template divided by source outline heel-to-toe length",
            "max_gap_fraction_of_length": gap_fraction,
            "note": "Geometric neighborhood chosen for this study, not official device wiring or exact polygon-edge contact. Does not affect the coordinates or channel order.",
            "matrix": adjacency.astype(int).tolist(),
            "boundary_gap_fraction": gap.tolist(),
        },
        "left_outline_xy": xy(outline, "left").tolist(),
        "right_outline_xy": xy(outline, "right").tolist(),
        "cells": cells,
        "subject_insole_sizes": dict(sorted(subjects.items(), key=lambda v: int(v[0][1:]))),
        "missing": {"template_original_insole_size": None,
                    "absolute_cell_centers_mm_by_size": None,
                    "exact_size_4_to_size_6_geometry_transform": None},
    }

    # Functional checks for numbering, mirror, partition, orientation, graph.
    assert coords.shape == (2, 1, 16, 2) and np.isfinite(coords).all()
    assert ((coords >= 0) & (coords <= 1)).all()
    np.testing.assert_allclose(coords[0, ..., 0], coords[1, ..., 0])
    np.testing.assert_allclose(coords[0, ..., 1] + coords[1, ..., 1], 1)
    assert sorted(sum(regions.values(), [])) == list(range(16))
    assert coords[0, 0, :4, 0].max() < coords[0, 0, 8:, 0].min()
    assert coords[1, 0, 8, 1] < coords[1, 0, 12, 1]  # figure: cell9 left of cell13
    assert np.array_equal(adjacency, adjacency.T) and not adjacency.diagonal().any()
    reached = {0}
    while True:
        expanded = reached | {j for i in reached for j in np.flatnonzero(adjacency[i])}
        if expanded == reached:
            break
        reached = expanded
    assert len(reached) == 16
    layout["validation"] = {"processed_sequences_area_checked": checked,
                            "subject_count": len(subjects),
                            "adjacency_edge_count": int(adjacency.sum() // 2),
                            "checks": "16-cell order, finite normalized coordinates, reflection, disjoint region coverage, figure orientation, symmetric connected adjacency, all processed per-size areas"}
    HERE.mkdir(exist_ok=True)
    (HERE / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n")
    with (HERE / "cells.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["foot", "cell_index", "cell_id", "region", "horizontal",
                         "AP", "area_cm2_size4", "area_cm2_size6", "neighbor_indices"])
        for side in ("left", "right"):
            for cell in cells:
                i = cell["cell_index"]
                writer.writerow([side, i, i + 1, cell["region"], *cell[side + "_xy"],
                                 areas["4"][i], areas["6"][i],
                                 " ".join(map(str, cell["neighbors"]))])
    np.savez_compressed(
        HERE / "layout_arrays.npz", coords=coords,
        cell_area_cm2_size4=np.broadcast_to(areas["4"], (2, 1, 16)).copy(),
        cell_area_cm2_size6=np.broadcast_to(areas["6"], (2, 1, 16)).copy(),
        adjacency=adjacency, boundary_gap_fraction=gap,
        region_id=region_ids, region_names=np.array(list(regions)),
        mirror_cell_indices=np.arange(16))
    print(json.dumps(layout["validation"], ensure_ascii=False, indent=2))


def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as effects
    from matplotlib.patches import Polygon

    layout = json.loads((HERE / "layout.json").read_text())
    colors = {"heel": "#3567a0", "midfoot": "#92928b", "forefoot": "#ad4141"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 9))
    for ax, side in zip(axes, ("left", "right")):
        for cell in layout["cells"]:
            ax.add_patch(Polygon(cell[side + "_polygon_xy"], facecolor=colors[cell["region"]],
                                 edgecolor="#222222", linewidth=1))
            x, y = cell[side + "_xy"]
            ax.plot(x, y, "o", color="white", markersize=3)
            ax.text(x, y + .022, str(cell["cell_id"]), ha="center", va="bottom",
                    color="white", fontsize=11,
                    path_effects=[effects.withStroke(linewidth=1.5, foreground="#333333")])
        ax.add_patch(Polygon(layout[side + "_outline_xy"], fill=False,
                             edgecolor="#111111", linewidth=1.6))
        ax.set(xlim=(-.04, 1.04), ylim=(-.03, 1.08), xlabel="Horizontal (within-foot normalized)",
               ylabel="AP: heel (0) to toe (1)", title=side.capitalize() + " insole")
        ax.set_aspect(2.4)
        ax.text(.5, 1.025, "TOE", ha="center", fontsize=10)
        ax.grid(alpha=.15)
    fig.suptitle("UnderPressure: 16 cells per foot, original channel order", fontsize=14)
    fig.text(.5, .025, "Official polygon template; size 4/6 share normalized positions.\n"
             "Blue: heel 1-4 | Gray: midfoot 5-8 | Red: forefoot 9-16\n"
             "White dots: polygon centroids. Coordinates are not millimeters.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .085, 1, .96))
    for suffix in ("png", "svg"):
        fig.savefig(HERE / ("layout_preview." + suffix), dpi=180)
    plt.close(fig)
    print("Rendered layout_preview.png and layout_preview.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--adjacency-gap-fraction", type=float, default=.02)
    args = parser.parse_args()
    if args.render_only:
        render()
    else:
        if not 0 < args.adjacency_gap_fraction < 1:
            parser.error("adjacency gap fraction must be between 0 and 1")
        build(args.adjacency_gap_fraction)
