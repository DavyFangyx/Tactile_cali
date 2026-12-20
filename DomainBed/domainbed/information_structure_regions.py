"""PCA label-region background panels and descriptive region-consistency
statistics for the information-structure analysis layer.

Regions are deterministic nearest-class-centroid (Voronoi) partitions fitted
on *source-training* display-plane PC1/PC2 coordinates only and rendered with
light background tints and dashed boundaries.  Derived quantities are
overlaid on the same display points and view; consistency tables are purely
descriptive display-region summaries and never replace formal readout,
relation or clustering metrics.
"""
from __future__ import annotations

import os

import numpy as np

from domainbed import information_structure as IS
from domainbed import information_structure_figures as FIG


REGION_BOUNDARY_STYLE = "dashed"
REGION_METHOD_NAME = IS.REGION_METHOD_NAME

CONSISTENCY_FIELDS = [
    "dataset", "fold", "scope", "coordinate_component", "coordinate_node",
    "coordinate_space", "base_node", "base_model_status", "region_method",
    "fit_support", "display_support", "row_kind", "status", "reason",
    "derived_node", "derived_kind", "derived_variant",
    "base_region_label", "base_true_label", "derived_label",
    "base_region_count", "base_region_total",
    "base_region_fraction_of_display",
    "base_region_fraction_of_base_label_valid",
    "derived_label_count", "derived_label_total",
    "derived_fraction_within_base_region",
    "derived_fraction_within_label",
    "base_label_fraction_within_region",
    "base_label_fraction_within_base_label",
    "base_region_purity_for_derived", "derived_majority_region",
    "derived_region_purity", "derived_region_agreement_rate",
    "derived_majority_region_base_agreement_rate",
    "weighted_derived_region_purity", "mean_derived_region_purity",
    "base_region_agreement_rate", "base_region_purity",
    "n_display_support", "n_pair", "n_base_label_valid",
    "n_derived_usable", "n_derived_labels_observed",
    "n_base_regions_observed", "n_unseen_base_labels",
    "n_unseen_derived_labels",
    "continuous_count", "continuous_mean", "continuous_std",
    "continuous_q25", "continuous_median", "continuous_q75",
    "continuous_min", "continuous_max",
    "is_descriptive_display_region_consistency",
    "not_formal_readout_or_prediction_performance",
    "not_causal_interpretation",
    "not_for_cross_encoder_axis_comparison",
    "fit_indices_hash", "fit_signature", "split_hash", "support_id",
    "notes",
]


def _tint(color, alpha=0.16):
    c = FIG._rgb(color)
    return tuple(255.0 * (1.0 - alpha) + c[k] * alpha for k in range(3))


def _diamond(canvas, x, y, r, fill, outline):
    pts = [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
    canvas.polygon(pts, fill=fill, outline=outline, width=1.2)


def region_overlay_panel_figure(
        x, y, region_model, base_point_labels=None,
        base_point_missing=None, overlay_mode="base",
        overlay_values=None, overlay_categories=None, overlay_missing=None,
        overlay_colors=None, overlay_continuous_range=None,
        overlay_name="", marker_groups=None, marker_labels=None,
        title="", caption="", xlabel="PC1", ylabel="PC2",
        xlim=None, ylim=None, grid_nx=36, grid_ny=28,
        region_colors=None):
    """Render light label-region background, dashed region boundaries,
    source-train fit-support centroids and display points/overlay."""
    width = 1260 if overlay_mode == "continuous" else 1190
    canvas = FIG.Canvas(width=width, height=740)
    canvas.text(20, 12, title, size=14, color=(20, 20, 20))
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if base_point_missing is None:
        base_point_missing = np.zeros(n, dtype=bool)
    base_point_missing = np.asarray(base_point_missing, dtype=bool)
    if overlay_missing is None:
        overlay_missing = np.zeros(n, dtype=bool)
    overlay_missing = np.asarray(overlay_missing, dtype=bool)
    centers = np.asarray(region_model.get("centers", []), dtype=np.float64)
    classes = list(region_model.get("classes", []))
    label_colors = region_colors or region_model.get("label_colors", {})
    if centers.ndim != 2 or centers.shape[0] == 0:
        raise ValueError("region model has no fitted centers")
    if xlim is None:
        if n and np.any(np.isfinite(x)):
            pad = 0.08 * max(1e-9, float(np.max(x) - np.min(x)))
            xlim = (float(np.min(x) - pad), float(np.max(x) + pad))
        else:
            c0 = centers[:, 0]
            pad = 0.08 * max(1e-9, float(np.max(c0) - np.min(c0)))
            xlim = (float(np.min(c0) - pad), float(np.max(c0) + pad))
    if ylim is None:
        if n and np.any(np.isfinite(y)):
            pad = 0.08 * max(1e-9, float(np.max(y) - np.min(y)))
            ylim = (float(np.min(y) - pad), float(np.max(y) + pad))
        else:
            c1 = centers[:, 1]
            pad = 0.08 * max(1e-9, float(np.max(c1) - np.min(c1)))
            ylim = (float(np.min(c1) - pad), float(np.max(c1) + pad))
    box = FIG._axes_box(canvas, left=72, top=44, right=300
                        if overlay_mode == "continuous" else 250,
                        bottom=155)
    geom = FIG._draw_axes(canvas, box, xlim, ylim, xlabel, ylabel)
    gx, gy, gw, gh, xmin, xmax, ymin, ymax = geom
    # ---- region background grid -------------------------------------------------
    nx = int(grid_nx)
    ny = int(grid_ny)
    grid = np.zeros((ny, nx), dtype=np.int64)
    for g in range(ny):
        cy = ymin + (g + 0.5) / ny * (ymax - ymin)
        for c in range(nx):
            cx = xmin + (c + 0.5) / nx * (xmax - xmin)
            d = (centers[:, 0] - cx) ** 2 + (centers[:, 1] - cy) ** 2
            grid[g, c] = int(np.argmin(d))
    cw = gw / nx
    ch = gh / ny
    for g in range(ny):
        py_top = gy + gh - ((g + 1) / ny) * gh
        for c in range(nx):
            px = gx + (c / nx) * gw
            ci = int(grid[g, c])
            cls = classes[ci % len(classes)]
            base_col = label_colors.get(str(cls), FIG._PALETTE[
                ci % len(FIG._PALETTE)])
            canvas.rect(px, py_top, cw + 1.0, ch + 1.0,
                        fill=_tint(base_col, 0.16), outline=None)
    # dashed region boundaries (merged grid-edge runs)
    boundary_color = (75, 75, 75)
    n_boundary_segments = 0
    # horizontal boundaries between grid row g and g+1
    for g in range(ny - 1):
        py = gy + gh - ((g + 1) / ny) * gh
        c = 0
        while c < nx:
            if grid[g, c] == grid[g + 1, c]:
                c += 1
                continue
            c0 = c
            while c < nx and grid[g, c] != grid[g + 1, c]:
                c += 1
            x1 = gx + (c0 / nx) * gw
            x2 = gx + (c / nx) * gw
            canvas.line(x1, py, x2, py, color=boundary_color, width=1.4,
                        dash=[6, 4])
            n_boundary_segments += 1
    # vertical boundaries between grid col c and c+1
    for c in range(nx - 1):
        px = gx + ((c + 1) / nx) * gw
        g = 0
        while g < ny:
            if grid[g, c] == grid[g, c + 1]:
                g += 1
                continue
            g0 = g
            while g < ny and grid[g, c] != grid[g, c + 1]:
                g += 1
            # grid row g is bottom-up; convert to pixel
            y1 = gy + gh - ((g0 + 0) / ny) * gh
            y2 = gy + gh - ((g + 1) / ny) * gh
            canvas.line(px, y1, px, y2, color=boundary_color, width=1.4,
                        dash=[6, 4])
            n_boundary_segments += 1
    # redraw axis frame border (grid draws over original)
    canvas.rect(gx, gy, gw, gh, fill=None, outline=(100, 100, 100), width=1)
    # fit-support class centroids (diamond markers)
    for ci, cl in enumerate(centers):
        if (xmin <= cl[0] <= xmax) and (ymin <= cl[1] <= ymax):
            px, py = FIG._map_point(float(cl[0]), float(cl[1]), geom)
            cls = classes[ci % len(classes)]
            col = label_colors.get(str(cls), FIG._PALETTE[
                ci % len(FIG._PALETTE)])
            _diamond(canvas, px, py, 7.0, fill=col, outline=(25, 25, 25))
    # ---- overlay/display points ------------------------------------------------
    cat_map = {}
    if overlay_mode == "categorical" or overlay_mode == "base":
        cats = list(overlay_categories or []) if overlay_mode == \
            "categorical" else []
        if overlay_mode == "base":
            cats = [str(c) for c in classes]
        for v in (base_point_labels if overlay_mode == "base"
                  else overlay_values) or []:
            if v is not None and str(v) not in [str(c) for c in cats]:
                pass
        for k, c in enumerate(cats):
            cat_map[str(c)] = k
        overlay_color_map = {}
        for k, c in enumerate(cats):
            if overlay_mode == "base":
                col = label_colors.get(str(c), FIG._PALETTE[
                    k % len(FIG._PALETTE)])
            else:
                col = (overlay_colors or {}).get(str(c))
                if col is None:
                    col = FIG._PALETTE[(k + 5) % len(FIG._PALETTE)]
            overlay_color_map[str(c)] = col
    else:
        overlay_color_map = {}
    vmin = vmax = None
    if overlay_mode == "continuous":
        vals = np.asarray(overlay_values, dtype=np.float64)
        if overlay_continuous_range is not None:
            vmin, vmax = [float(z) for z in overlay_continuous_range]
        else:
            fv = vals[~overlay_missing & np.isfinite(vals)] \
                if len(vals) else np.zeros(0)
            if len(fv):
                vmin, vmax = float(np.min(fv)), float(np.max(fv))
            else:
                vmin, vmax = 0.0, 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
    mg = None if marker_groups is None else np.asarray(marker_groups)
    # draw points (missing last on top so gray visible)
    order = np.argsort(np.asarray(
        overlay_missing if overlay_mode != "base" else base_point_missing,
        dtype=bool).astype(int) if overlay_mode != "base" else
        np.asarray(base_point_missing, dtype=bool).astype(int))
    for i in order.tolist():
        if i >= n or not (np.isfinite(x[i]) and np.isfinite(y[i])):
            continue
        px, py = FIG._map_point(float(x[i]), float(y[i]), geom)
        if overlay_mode == "base":
            miss = bool(base_point_missing[i])
            if miss:
                col = (175, 175, 175)
            else:
                v = base_point_labels[i] if base_point_labels is not None \
                    else None
                col = overlay_color_map.get(str(v),
                                             (70, 70, 70))
            shape = "circle"
        elif overlay_mode == "categorical":
            miss = bool(overlay_missing[i])
            if miss:
                col = (175, 175, 175)
            else:
                v = overlay_values[i] if overlay_values is not None else None
                col = overlay_color_map.get(str(v), (70, 70, 70))
            shape = "triangle"
        else:
            miss = bool(overlay_missing[i])
            if miss:
                col = (175, 175, 175)
            else:
                v = float(overlay_values[i]) if np.isfinite(
                    overlay_values[i]) else vmin
                col = FIG._cont_color((v - vmin) / (vmax - vmin))
            shape = "triangle"
        if mg is not None and len(mg) > i:
            shape = ["circle", "triangle", "square"][int(mg[i]) % 3]
        r = 3.2 if n <= 1200 else 2.2
        canvas.circle(px, py, r, fill=col, outline=None, shape=shape)
    # ---- legend: base regions + fit support + overlay -------------------------
    lx = gx + gw + 14
    ly = gy + 4
    canvas.text(lx, ly, "Base label regions (fit: source_train, PC1/PC2)",
                size=10, color=(20, 20, 20))
    ly += 18
    for cls in classes:
        sc = str(cls)
        col = label_colors.get(sc, FIG._PALETTE[
            len(cat_map) % len(FIG._PALETTE)])
        canvas.rect(lx, ly, 12, 12, fill=_tint(col, 0.16),
                    outline=(120, 120, 120), width=1)
        canvas.circle(lx + 18, ly + 6, 3.5, fill=col, outline=None)
        canvas.text(lx + 26, ly, sc[:26], size=9, color=(40, 40, 40))
        ly += 16
    canvas.line(lx, ly + 6, lx + 36, ly + 6, color=boundary_color,
                width=1.4, dash=[6, 4])
    canvas.text(lx + 42, ly, "dashed region boundary", size=9,
                color=(50, 50, 50))
    ly += 18
    _diamond(canvas, lx + 7, ly + 6, 6.0,
             fill=(220, 220, 220), outline=(25, 25, 25))
    canvas.text(lx + 18, ly, "fit-support centroid (source train)", size=9,
                color=(50, 50, 50))
    ly += 22
    if overlay_mode == "base":
        canvas.text(lx, ly, f"Display points: base labels ({n})", size=10,
                    color=(20, 20, 20))
        ly += 16
        n_miss = int(base_point_missing.sum())
        if n_miss:
            canvas.circle(lx + 5, ly + 5, 4, fill=(175, 175, 175),
                          outline=None)
            canvas.text(lx + 14, ly, f"missing base label ({n_miss})",
                        size=9, color=(80, 80, 80))
            ly += 15
    elif overlay_mode == "categorical":
        canvas.text(lx, ly, f"Overlay: {overlay_name} (categorical)",
                    size=10, color=(20, 20, 20))
        ly += 17
        cats = list(overlay_categories or [])
        for k, c in enumerate(cats[:18]):
            col = overlay_color_map.get(str(c),
                                        FIG._PALETTE[(k + 5) %
                                                     len(FIG._PALETTE)])
            canvas.circle(lx + 6, ly + 5, 4, fill=col, outline=None,
                          shape="triangle")
            canvas.text(lx + 15, ly, str(c)[:28], size=9,
                        color=(40, 40, 40))
            ly += 15
        n_miss = int(overlay_missing.sum())
        canvas.circle(lx + 5, ly + 5, 4, fill=(175, 175, 175),
                      outline=None, shape="triangle")
        canvas.text(lx + 14, ly, f"unavailable/missing ({n_miss})", size=9,
                    color=(80, 80, 80))
        ly += 16
    else:
        canvas.text(lx, ly, f"Overlay: {overlay_name} (continuous)",
                    size=10, color=(20, 20, 20))
        ly += 18
        ch = 120
        for i in range(64):
            t = 1.0 - i / 63.0
            canvas.rect(lx, ly + i * ch / 64.0, 14, ch / 64.0 + 1,
                        fill=FIG._cont_color(t), outline=None)
        canvas.rect(lx, ly, 14, ch, fill=None, outline=(90, 90, 90),
                    width=1)
        canvas.text(lx + 19, ly - 2, f"{vmax:.4g}", size=9,
                    color=(50, 50, 50))
        canvas.text(lx + 19, ly + ch - 8, f"{vmin:.4g}", size=9,
                    color=(50, 50, 50))
        ly += ch + 10
        n_miss = int(overlay_missing.sum())
        canvas.circle(lx + 5, ly + 5, 4, fill=(175, 175, 175),
                      outline=None, shape="triangle")
        canvas.text(lx + 14, ly, f"unavailable/missing ({n_miss})", size=9,
                    color=(80, 80, 80))
        ly += 16
    if mg is not None and len(np.unique(mg)) > 1:
        ml = marker_labels or [f"group{g}" for g in np.unique(mg)]
        for gi, g in enumerate(np.unique(mg)):
            shape = ["circle", "triangle", "square"][int(g) % 3]
            canvas.circle(lx + 5, ly + 5, 4, fill=(90, 90, 90), shape=shape)
            lbl = ml[int(g)] if int(g) < len(ml) else str(g)
            canvas.text(lx + 15, ly, str(lbl), size=9, color=(60, 60, 60))
            ly += 15
    FIG._draw_caption(canvas, caption)
    canvas._region_boundary_segments = n_boundary_segments
    return canvas


# ---------------------------------------------------------------------------
# Helper extraction (base labels / overlay specs / display selections)
# ---------------------------------------------------------------------------
def _base_label_global(base_id, task_info, attr_nodes, node_states_all, N):
    bid = str(base_id)
    if bid in ("task.action", "action"):
        labels = np.asarray(task_info["labels"], dtype=object)
        valid = np.asarray(task_info["valid"], dtype=bool)
        return {
            "available": True, "node_id": IS.TASK_NODE_ID,
            "labels": labels, "valid": valid,
            "declared_categories": list(task_info.get(
                "declared_categories", [])),
            "kind": "task_action_original_classes",
            "reason": "",
        }
    node = None
    for n in attr_nodes:
        if n.get("node_id") == bid:
            node = n
            break
    if node is None:
        return {"available": False, "node_id": bid, "labels": None,
                "valid": None, "declared_categories": [],
                "kind": "unavailable", "reason": "base_label_node_unavailable"}
    if node.get("attribute_kind") != "categorical_identity" and \
            node.get("labels") is None:
        return {
            "available": False, "node_id": bid, "labels": None,
            "valid": None, "declared_categories": [],
            "kind": "unsupported",
            "reason": "base_label_node_not_categorical_identity_labels",
        }
    labels = np.asarray(node["labels"], dtype=object)
    valid = np.asarray(node["valid"], dtype=bool)
    return {
        "available": True, "node_id": bid, "labels": labels, "valid": valid,
        "declared_categories": list(node.get("categories_declared", []) or []),
        "kind": "original_categories",
        "reason": "",
    }


def _overlay_specs_fold(attr_nodes, encode_ids, node_states_all, args):
    requested = args.get("pca_region_overlays")
    specs = []
    seen = set()
    if requested is not None:
        candidates = [str(x) for x in requested]
    else:
        candidates = [n["node_id"] for n in attr_nodes] + \
            [f"latent.{cid}" for cid in encode_ids]
    for nid in candidates:
        if nid in seen:
            continue
        seen.add(nid)
        if nid not in node_states_all:
            specs.append({"node_id": nid, "kind": "unavailable",
                          "reason": "overlay_node_unavailable"})
            continue
        node = next((n for n in attr_nodes if n.get("node_id") == nid), None)
        if node is not None:
            kind = node.get("attribute_kind", "attribute")
            if kind == "categorical_identity":
                specs.append({"node_id": nid, "kind": "categorical_attribute",
                              "attribute_kind": kind, "node": node})
            elif node.get("values") is not None:
                specs.append({"node_id": nid, "kind": "continuous_attribute",
                              "attribute_kind": kind, "node": node})
            else:
                specs.append({"node_id": nid, "kind": "categorical_attribute",
                              "attribute_kind": kind, "node": node})
        else:
            specs.append({"node_id": nid, "kind": "categorical_cluster",
                          "attribute_kind": "latent_cluster"})
    return specs


def _build_overlay_settings(specs, attr_nodes, node_states_all,
                            encode_ids, scopes, scope_idx_map):
    """Consistent categories/colors/continuous ranges per overlay node across
    scopes and base panels (labels and color mappings are shared)."""
    settings = {}
    for sp in specs:
        nid = sp["node_id"]
        if sp["kind"] == "unavailable":
            settings[nid] = {"status": "unavailable",
                             "reason": sp.get("reason")}
            continue
        node = sp.get("node")
        if sp["kind"] == "categorical_attribute":
            if node is not None and node.get("labels") is not None:
                raw = np.asarray(node["labels"], dtype=object)
                val = np.asarray(node["valid"], dtype=bool)
                cats = sorted(set(IS.format_label(x) for x, v in
                                  zip(raw.tolist(), val.tolist())
                                  if v and x is not None))
            else:
                cats = []
                for sc in scopes:
                    st = node_states_all[nid]["scope_states"][sc]
                    for x, v in zip(st["labels"].tolist(),
                                    st["valid"].tolist()):
                        if v and x is not None:
                            cats.append(IS.format_label(x))
                cats = sorted(set(cats))
            colors = {c: list(FIG._PALETTE[(k + 5) %
                                           len(FIG._PALETTE)])[:3]
                      for k, c in enumerate(cats)}
            settings[nid] = {"status": "valid", "mode": "categorical",
                             "categories": cats, "colors": colors,
                             "kind": sp["kind"]}
        elif sp["kind"] == "categorical_cluster":
            info = node_states_all[nid]
            qp = info.get("quantizer_params", {}) or {}
            occ = qp.get("occupied_clusters") or []
            cats = [str(i) for i in sorted(set(int(x) for x in occ))]
            if not cats:
                kf = int(info.get("k_fit") or qp.get("k_fit") or 0)
                cats = [str(i) for i in range(max(0, kf))]
            colors = {c: list(FIG._PALETTE[(k + 5) %
                                           len(FIG._PALETTE)])[:3]
                      for k, c in enumerate(cats)}
            settings[nid] = {"status": "valid", "mode": "categorical",
                             "categories": cats, "colors": colors,
                             "kind": sp["kind"]}
        else:  # continuous_attribute
            vals = np.asarray(node["values"], dtype=np.float64)
            valid = np.asarray(node["valid"], dtype=bool)
            fv = vals[valid & np.isfinite(vals)]
            if len(fv):
                vmin, vmax = float(np.min(fv)), float(np.max(fv))
            else:
                vmin, vmax = 0.0, 1.0
            if vmax <= vmin:
                vmax = vmin + 1.0
            settings[nid] = {
                "status": "valid" if len(fv) else "unavailable",
                "reason": "" if len(fv) else "no_finite_continuous_values",
                "mode": "continuous",
                "continuous_range": [vmin, vmax],
                "kind": sp["kind"],
                "unit": (node.get("unit") if node is not None else ""),
            }
    return settings


def _region_display_selection(comp_result, scope, scope_idx, cap, seed):
    all_idx = np.asarray(comp_result.get("all_indices", []), dtype=np.int64)
    spos = np.asarray((comp_result.get("scope_positions") or {}).get(
        scope, []), dtype=np.int64)
    coords = comp_result.get("coords2d")
    comp_status = comp_result.get("comp_status_all") or {}
    n_scope = len(scope_idx)
    if coords is None or len(spos) != n_scope:
        return {
            "eligible_mask": np.zeros(n_scope, dtype=bool),
            "n_eligible": 0, "sel_local": np.zeros(0, dtype=np.int64),
            "sel_global": np.zeros(0, dtype=np.int64),
            "x": np.zeros(0), "y": np.zeros(0),
            "display_hash": IS.hash_indices([]),
        }
    c_scope = np.asarray(coords, dtype=np.float64)[spos]
    elig = (np.asarray(comp_status.get("valid_full",
                                       np.zeros(len(all_idx), bool)))[spos] &
            np.isfinite(c_scope[:, 0]) & np.isfinite(c_scope[:, 1]))
    elig_local = np.where(elig)[0]
    chosen = IS._deterministic_subset(len(elig_local), cap, seed)
    sel_local = elig_local[chosen]
    sel_global = np.asarray(scope_idx, dtype=np.int64)[sel_local]
    sel_coords = c_scope[sel_local]
    return {
        "eligible_mask": elig,
        "n_eligible": int(elig.sum()),
        "sel_local": sel_local,
        "sel_global": sel_global,
        "x": sel_coords[:, 0] if len(sel_coords) else np.zeros(0),
        "y": sel_coords[:, 1] if len(sel_coords) else np.zeros(0),
        "display_hash": IS.hash_indices(sel_global),
    }


def _view_limits(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0:
        return [-1.0, 1.0], [-1.0, 1.0]
    xpad = 0.08 * max(1e-9, float(np.nanmax(x) - np.nanmin(x)))
    ypad = 0.08 * max(1e-9, float(np.nanmax(y) - np.nanmin(y)))
    return ([float(np.nanmin(x) - xpad), float(np.nanmax(x) + xpad)],
            [float(np.nanmin(y) - ypad), float(np.nanmax(y) + ypad)])


# ---------------------------------------------------------------------------
# Descriptive display-region consistency statistics
# ---------------------------------------------------------------------------
def _cons_base_row(dataset, fold_id, scope, cr, model, base_id, split_hash):
    coord_node = model.get("coordinate_node", f"latent.{cr.get('component_id','')}")
    row = {f: "" for f in CONSISTENCY_FIELDS}
    row.update({
        "dataset": dataset, "fold": int(fold_id), "scope": scope,
        "coordinate_component": model["coordinate_component"],
        "coordinate_node": coord_node,
        "coordinate_space": (
            f"PC1_PC2_display_plane_of_{coord_node}"
            f"__encoder_specific_not_aligned_across_encoders"),
        "base_node": base_id,
        "base_model_status": model.get("status"),
        "region_method": model.get("method", REGION_METHOD_NAME),
        "fit_support": "source_train", "display_support": scope,
        "derived_node": "", "derived_kind": "", "derived_variant": "",
        "base_region_label": "", "base_true_label": "", "derived_label": "",
        "is_descriptive_display_region_consistency": True,
        "not_formal_readout_or_prediction_performance": True,
        "not_causal_interpretation": True,
        "not_for_cross_encoder_axis_comparison": True,
        "fit_indices_hash": model.get("fit_indices_hash"),
        "fit_signature": model.get("fit_signature"),
        "split_hash": split_hash,
        "notes": (
            "descriptive consistency on display-plane PC1/PC2 fitted label "
            "regions (source_train fit support); not formal readout / "
            "prediction performance, not causal, not cross-encoder axis "
            "comparison"),
    })
    return row


def compute_base_region_stats(dataset, fold_id, scope, scope_idx, cr,
                              model, base_model, split_hash):
    """Region assignment agreement/purity and base-label confusion/occupancy
    on the full eligible display scope support (never the plot subsample)."""
    rows = []
    scope_idx = np.asarray(scope_idx, dtype=np.int64)
    base_row = _cons_base_row(dataset, fold_id, scope, cr, model,
                              base_model["node_id"], split_hash)
    if model.get("status") != "valid":
        row = dict(base_row)
        row.update({
            "row_kind": "region_model_skipped",
            "status": model.get("status"), "reason": model.get("reason"),
            "n_display_support": 0, "n_pair": 0,
        })
        return [row], {
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"],
            "status": model.get("status"),
            "reason": model.get("reason"),
            "row_kind": "region_model_summary",
        }
    coords = cr.get("coords2d")
    spos = np.asarray((cr.get("scope_positions") or {}).get(scope, []),
                      dtype=np.int64)
    comp_status = cr.get("comp_status_all") or {}
    if coords is None or len(spos) != len(scope_idx):
        row = dict(base_row)
        row.update({
            "row_kind": "region_model_skipped",
            "status": "insufficient_data",
            "reason": "no_display_coordinates_for_scope",
            "n_display_support": 0, "n_pair": 0,
        })
        return [row], {
            "row_kind": "region_model_summary",
            "status": "insufficient_data",
            "reason": "no_display_coordinates_for_scope",
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"],
        }
    c_scope = np.asarray(coords, dtype=np.float64)[spos]
    elig = (np.asarray(comp_status.get("valid_full",
                                       np.zeros(len(cr.get("all_indices", [])),
                                                bool)))[spos] &
            np.isfinite(c_scope[:, 0]) & np.isfinite(c_scope[:, 1]))
    n_disp = int(elig.sum())
    if n_disp == 0:
        row = dict(base_row)
        row.update({
            "row_kind": "region_model_skipped",
            "status": "insufficient_data",
            "reason": "empty_eligible_display_support", "n_display_support": 0,
            "n_pair": 0,
        })
        return [row], {
            "row_kind": "region_model_summary",
            "status": "insufficient_data",
            "reason": "empty_eligible_display_support",
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"],
        }
    assigned_labels, _ = IS.assign_label_regions(c_scope, model)
    # map scope_idx matrices back to display positions
    base_labels_scope = np.asarray(
        [IS.format_label(base_model["labels"][int(gi)])
         if base_model["labels"][int(gi)] is not None else None
         for gi in scope_idx.tolist()], dtype=object)
    base_valid_scope = np.asarray(base_model["valid"], dtype=bool)[scope_idx]
    base_usable = base_valid_scope & np.asarray(
        [x is not None for x in base_labels_scope], dtype=bool)
    eval_mask = elig & base_usable & np.asarray(
        [x is not None for x in assigned_labels], dtype=bool)
    n_eval = int(eval_mask.sum())
    classes = list(model["classes"])
    assigned_elig = assigned_labels[elig]
    region_counts = {c: int(sum(1 for x in assigned_elig
                                if str(x) == str(c))) for c in classes}
    region_counts_all = {}
    for x in assigned_elig:
        region_counts_all[str(x)] = region_counts_all.get(str(x), 0) + 1
    # base agreement / purity
    agree = None
    purity = None
    if n_eval > 0:
        match = 0
        per_region_true = {}
        true_totals = {}
        for i in np.where(eval_mask)[0].tolist():
            r = str(assigned_labels[i])
            t = str(base_labels_scope[i])
            if r == t:
                match += 1
            per_region_true.setdefault(r, {})
            per_region_true[r][t] = per_region_true[r].get(t, 0) + 1
            true_totals[t] = true_totals.get(t, 0) + 1
        agree = float(match) / float(n_eval)
        purity = float(sum(max(d.values()) for d in per_region_true.values())) \
            / float(n_eval)
    else:
        per_region_true = {}
        true_totals = {}
    unseen_base = sorted(set(
        str(base_labels_scope[i]) for i in np.where(eval_mask)[0].tolist()
        if str(base_labels_scope[i]) not in set(str(c) for c in classes)))
    sup_summary = {
        "dataset": dataset, "fold": int(fold_id), "scope": scope,
        "coordinate_component": model["coordinate_component"],
        "coordinate_node": model.get("coordinate_node"),
        "base_node": base_model["node_id"],
        "status": "valid", "reason": "",
        "fit_support": "source_train", "display_support": scope,
        "n_display_support": n_disp,
        "n_base_label_valid": int((elig & base_usable).sum()),
        "n_pair": n_eval,
        "base_region_agreement_rate": agree,
        "base_region_purity": purity,
        "n_unseen_base_labels": len(unseen_base),
        "unseen_base_labels": unseen_base,
        "fit_indices_hash": model.get("fit_indices_hash"),
        "fit_signature": model.get("fit_signature"),
        "is_descriptive_display_region_consistency": True,
        "not_formal_readout_or_prediction_performance": True,
        "not_causal_interpretation": True,
    }
    # summary row
    srow = dict(base_row)
    srow.update({
        "row_kind": "base_region_summary", "status": "valid", "reason": "",
        "n_display_support": n_disp,
        "n_pair": n_eval,
        "n_base_label_valid": int((elig & base_usable).sum()),
        "n_base_regions_observed": int(len(region_counts_all)),
        "base_region_agreement_rate": agree,
        "base_region_purity": purity,
        "n_unseen_base_labels": len(unseen_base),
        "support_id": IS._hash_obj({
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"], "kind": "base_region_summary"}),
    })
    rows.append(srow)
    # occupancy rows
    for r in classes:
        cnt = region_counts.get(r, 0)
        row = dict(base_row)
        row.update({
            "row_kind": "base_region_occupancy", "status": "valid",
            "base_region_label": str(r), "base_region_count": cnt,
            "base_region_total": cnt,
            "base_region_fraction_of_display":
                (float(cnt) / n_disp if n_disp else None),
            "n_display_support": n_disp, "n_pair": n_disp,
            "support_id": IS._hash_obj({
                "dataset": dataset, "fold": int(fold_id), "scope": scope,
                "coordinate_component": model["coordinate_component"],
                "base_node": base_model["node_id"],
                "base_region": str(r), "kind": "occupancy"}),
        })
        rows.append(row)
    # base label confusion within regions
    for r, d in sorted(per_region_true.items()):
        rtot = sum(d.values())
        for t, cnt in sorted(d.items()):
            row = dict(base_row)
            row.update({
                "row_kind": "base_region_confusion", "status": "valid",
                "base_region_label": r, "base_true_label": t,
                "base_region_count": int(cnt),
                "base_region_total": int(rtot),
                "base_region_fraction_of_display":
                    (float(rtot) / n_disp if n_disp else None),
                "base_label_fraction_within_region":
                    (float(cnt) / rtot if rtot else None),
                "base_label_fraction_within_base_label":
                    (float(cnt) / true_totals.get(t, cnt)
                     if true_totals.get(t) else None),
                "n_display_support": n_disp, "n_pair": n_eval,
                "support_id": IS._hash_obj({
                    "dataset": dataset, "fold": int(fold_id), "scope": scope,
                    "coordinate_component": model["coordinate_component"],
                    "base_node": base_model["node_id"],
                    "region": r, "true": t, "kind": "base_confusion"}),
            })
            rows.append(row)
    return rows, sup_summary


def _sort_label_strings(vals):
    def key(s):
        try:
            return (0, float(s), s)
        except Exception:
            return (1, 0.0, s)
    return sorted(set(vals), key=key)


def _continuous_summary(vals):
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {"count": 0, "mean": None, "std": None, "q25": None,
                "median": None, "q75": None, "min": None, "max": None}
    return {
        "count": int(len(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "q25": float(np.quantile(vals, 0.25, method="linear")),
        "median": float(np.quantile(vals, 0.50, method="linear")),
        "q75": float(np.quantile(vals, 0.75, method="linear")),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def compute_overlay_region_stats(dataset, fold_id, scope, scope_idx, cr,
                                 model, base_model, overlay_spec,
                                 overlay_state, overlay_setting, split_hash):
    rows = []
    nid = overlay_spec["node_id"]
    base_row = _cons_base_row(dataset, fold_id, scope, cr, model,
                              base_model["node_id"], split_hash)
    base_row["derived_node"] = nid
    base_row["derived_kind"] = overlay_spec.get("kind", "")
    base_row["derived_variant"] = (
        "discrete_labels_from_quantizer_or_original_categories")
    if overlay_setting.get("status") != "valid":
        row = dict(base_row)
        row.update({
            "row_kind": "overlay_summary", "status": "skipped",
            "reason": overlay_setting.get("reason") or
                      "overlay_setting_unavailable",
            "n_display_support": 0, "n_pair": 0,
        })
        return [row], {
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"], "derived_node": nid,
            "status": "skipped",
            "reason": row["reason"], "row_kind": "overlay_summary",
        }
    scope_idx = np.asarray(scope_idx, dtype=np.int64)
    coords = cr.get("coords2d")
    spos = np.asarray((cr.get("scope_positions") or {}).get(scope, []),
                      dtype=np.int64)
    comp_status = cr.get("comp_status_all") or {}
    if coords is None or len(spos) != len(scope_idx):
        row = dict(base_row)
        row.update({
            "row_kind": "overlay_summary", "status": "skipped",
            "reason": "no_display_coordinates_for_scope",
            "n_display_support": 0, "n_pair": 0,
        })
        return [row], {
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"], "derived_node": nid,
            "status": "skipped", "reason": "no_display_coordinates_for_scope",
            "row_kind": "overlay_summary",
        }
    c_scope = np.asarray(coords, dtype=np.float64)[spos]
    elig = (np.asarray(comp_status.get("valid_full",
                                       np.zeros(len(cr.get("all_indices", [])),
                                                bool)))[spos] &
            np.isfinite(c_scope[:, 0]) & np.isfinite(c_scope[:, 1]))
    n_disp = int(elig.sum())
    assigned_labels, _ = IS.assign_label_regions(c_scope, model)
    o_labels = np.asarray(overlay_state["labels"], dtype=object)
    o_valid = np.asarray(overlay_state["valid"], dtype=bool)
    o_status = np.asarray(overlay_state["status"], dtype=object)
    usable = o_valid & np.asarray([x is not None for x in o_labels],
                                  dtype=bool)
    n_usable = int((elig & usable).sum())
    if n_usable == 0:
        row = dict(base_row)
        row.update({
            "row_kind": "overlay_summary", "status": "skipped",
            "reason": "no_usable_overlay_labels_in_scope",
            "n_display_support": n_disp, "n_pair": 0,
        })
        return [row], {
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"], "derived_node": nid,
            "status": "skipped",
            "reason": "no_usable_overlay_labels_in_scope",
            "row_kind": "overlay_summary",
        }
    common = elig & usable & np.asarray(
        [x is not None for x in assigned_labels], dtype=bool)
    n_pair = int(common.sum())
    if n_pair == 0:
        row = dict(base_row)
        row.update({
            "row_kind": "overlay_summary", "status": "skipped",
            "reason": "empty_overlay_region_support",
            "n_display_support": n_disp, "n_pair": 0,
        })
        return [row], {
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"], "derived_node": nid,
            "status": "skipped", "reason": "empty_overlay_region_support",
            "row_kind": "overlay_summary",
        }
    common_idx = np.where(common)[0]
    derived_vals = [IS.format_label(o_labels[i]) for i in common_idx.tolist()]
    region_vals = [str(assigned_labels[i]) for i in common_idx.tolist()]
    base_true_scope = np.asarray(
        [IS.format_label(base_model["labels"][int(gi)])
         if base_model["labels"][int(gi)] is not None else None
         for gi in scope_idx.tolist()], dtype=object)
    base_usable_scope = np.asarray(base_model["valid"], dtype=bool)[scope_idx] \
        & np.asarray([x is not None for x in base_true_scope], dtype=bool)
    base_true_common = [base_true_scope[i] for i in common_idx.tolist()]
    base_valid_common = [bool(base_usable_scope[i])
                         for i in common_idx.tolist()]
    classes = [str(c) for c in model["classes"]]
    derived_labels = _sort_label_strings(derived_vals)
    region_order = [r for r in classes if r in set(region_vals)] + \
        sorted(set(region_vals) - set(classes))
    counts = {}
    region_totals = {r: 0 for r in region_order}
    derived_totals = {d: 0 for d in derived_labels}
    for r, d in zip(region_vals, derived_vals):
        counts[(r, d)] = counts.get((r, d), 0) + 1
        region_totals[r] = region_totals.get(r, 0) + 1
        derived_totals[d] = derived_totals.get(d, 0) + 1
    per_derived = {}
    for d in derived_labels:
        d_tot = derived_totals[d]
        rcounts = [(r, counts.get((r, d), 0)) for r in region_order]
        maj_r, maj_c = max(rcounts, key=lambda kv: (kv[1], -region_order.index(
            kv[0])))
        base_ag = None
        n_base_d = 0
        hit = 0
        for jj, gi in enumerate(common_idx.tolist()):
            if derived_vals[jj] != d:
                continue
            if base_valid_common[jj]:
                n_base_d += 1
                if str(base_true_common[jj]) == maj_r:
                    hit += 1
        if n_base_d:
            base_ag = float(hit) / n_base_d
        per_derived[d] = {
            "derived_label": d, "derived_label_count": int(d_tot),
            "derived_majority_region": maj_r,
            "derived_region_purity": float(maj_c) / d_tot if d_tot else None,
            "derived_majority_region_base_agreement_rate": base_ag,
        }
        row = dict(base_row)
        row.update({
            "row_kind": "overlay_derived_label_summary", "status": "valid",
            "derived_label": d, "derived_label_count": int(d_tot),
            "derived_label_total": int(d_tot),
            "derived_majority_region": maj_r,
            "derived_region_purity": per_derived[d][
                "derived_region_purity"],
            "derived_majority_region_base_agreement_rate": base_ag,
            "n_display_support": n_disp, "n_pair": n_pair,
            "n_derived_usable": n_usable,
            "support_id": IS._hash_obj({
                "dataset": dataset, "fold": int(fold_id), "scope": scope,
                "coordinate_component": model["coordinate_component"],
                "base_node": base_model["node_id"], "derived_node": nid,
                "derived_label": d, "kind": "derived_label_summary"}),
        })
        rows.append(row)
    # confusion rows (all region x derived label cells including zeros)
    for r in region_order:
        rtot = region_totals.get(r, 0)
        for d in derived_labels:
            cnt = counts.get((r, d), 0)
            dtot = derived_totals.get(d, 0)
            row = dict(base_row)
            row.update({
                "row_kind": "overlay_confusion", "status": "valid",
                "base_region_label": r, "derived_label": d,
                "base_region_count": int(rtot),
                "base_region_total": int(rtot),
                "derived_label_count": int(cnt),
                "derived_label_total": int(dtot),
                "base_region_fraction_of_display":
                    (float(rtot) / n_disp if n_disp else None),
                "derived_fraction_within_base_region":
                    (float(cnt) / rtot if rtot else None),
                "derived_fraction_within_label":
                    (float(cnt) / dtot if dtot else None),
                "derived_majority_region":
                    per_derived[d]["derived_majority_region"],
                "derived_region_purity":
                    per_derived[d]["derived_region_purity"],
                "n_display_support": n_disp, "n_pair": n_pair,
                "n_derived_usable": n_usable,
                "support_id": IS._hash_obj({
                    "dataset": dataset, "fold": int(fold_id),
                    "scope": scope,
                    "coordinate_component": model["coordinate_component"],
                    "base_node": base_model["node_id"], "derived_node": nid,
                    "region": r, "derived_label": d,
                    "kind": "overlay_confusion"}),
            })
            rows.append(row)
    # summary totals
    weighted_purity = float(sum(max(
        counts.get((r, d), 0) for r in region_order)
        for d in derived_labels)) / float(n_pair)
    mean_purity = float(np.mean([
        per_derived[d]["derived_region_purity"] for d in derived_labels
        if per_derived[d]["derived_region_purity"] is not None]))
    maj_ag_hits, maj_ag_tot = 0, 0
    for r, d, bt, bv in zip(region_vals, derived_vals,
                            base_true_common, base_valid_common):
        if not bv:
            continue
        maj_ag_tot += 1
        if str(bt) == per_derived[d]["derived_majority_region"]:
            maj_ag_hits += 1
    maj_ag = (float(maj_ag_hits) / maj_ag_tot) if maj_ag_tot else None
    n_unseen_base = sum(
        1 for jj, i in enumerate(common_idx.tolist())
        if base_valid_common[jj] and
        str(base_true_common[jj]) not in set(classes))
    n_unseen_derived = int(sum(
        1 for i in common_idx.tolist()
        if str(o_status[i]) == "unseen_value"))
    summary = {
        "dataset": dataset, "fold": int(fold_id), "scope": scope,
        "coordinate_component": model["coordinate_component"],
        "coordinate_node": model.get("coordinate_node"),
        "base_node": base_model["node_id"], "derived_node": nid,
        "derived_kind": overlay_spec.get("kind", ""),
        "status": "valid", "reason": "",
        "fit_support": "source_train", "display_support": scope,
        "n_display_support": n_disp, "n_pair": n_pair,
        "n_base_label_valid": int((elig & base_usable_scope).sum()),
        "n_derived_usable": n_usable,
        "n_derived_labels_observed": len(derived_labels),
        "n_base_regions_observed": len(region_order),
        "weighted_derived_region_purity": weighted_purity,
        "mean_derived_region_purity": mean_purity,
        "derived_region_agreement_rate": weighted_purity,
        "derived_majority_region_base_agreement_rate": maj_ag,
        "n_unseen_base_labels": int(n_unseen_base),
        "n_unseen_derived_labels": n_unseen_derived,
        "per_derived_label": per_derived,
        "region_counts": region_totals,
        "derived_counts": derived_totals,
        "fit_indices_hash": model.get("fit_indices_hash"),
        "fit_signature": model.get("fit_signature"),
        "is_descriptive_display_region_consistency": True,
        "not_formal_readout_or_prediction_performance": True,
        "not_causal_interpretation": True,
        "not_for_cross_encoder_axis_comparison": True,
    }
    srow = dict(base_row)
    srow.update({
        "row_kind": "overlay_summary", "status": "valid", "reason": "",
        "n_display_support": n_disp, "n_pair": n_pair,
        "n_base_label_valid": int((elig & base_usable_scope).sum()),
        "n_derived_usable": n_usable,
        "n_derived_labels_observed": len(derived_labels),
        "n_base_regions_observed": len(region_order),
        "n_unseen_base_labels": int(n_unseen_base),
        "n_unseen_derived_labels": n_unseen_derived,
        "weighted_derived_region_purity": weighted_purity,
        "mean_derived_region_purity": mean_purity,
        "derived_region_agreement_rate": weighted_purity,
        "derived_majority_region_base_agreement_rate": maj_ag,
        "support_id": IS._hash_obj({
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "coordinate_component": model["coordinate_component"],
            "base_node": base_model["node_id"], "derived_node": nid,
            "kind": "overlay_summary"}),
    })
    rows.append(srow)
    # continuous distribution per base region (when scalar attribute values)
    node = overlay_spec.get("node")
    if node is not None and node.get("values") is not None:
        vals_g = np.asarray(node["values"], dtype=np.float64)
        valid_g = np.asarray(node["valid"], dtype=bool)
        cont_vals = vals_g[scope_idx][common]
        cont_valid = valid_g[scope_idx][common] & np.isfinite(cont_vals)
        all_stats = _continuous_summary(cont_vals[cont_valid])
        for r in region_order:
            sel = np.asarray([str(x) == r for x in region_vals],
                             dtype=bool) & cont_valid
            st = _continuous_summary(cont_vals[sel])
            row = dict(base_row)
            row.update({
                "row_kind": "overlay_continuous_by_region", "status": "valid",
                "base_region_label": r,
                "continuous_count": st["count"],
                "continuous_mean": st["mean"], "continuous_std": st["std"],
                "continuous_q25": st["q25"],
                "continuous_median": st["median"],
                "continuous_q75": st["q75"],
                "continuous_min": st["min"], "continuous_max": st["max"],
                "n_display_support": n_disp, "n_pair": n_pair,
                "support_id": IS._hash_obj({
                    "dataset": dataset, "fold": int(fold_id),
                    "scope": scope,
                    "coordinate_component": model["coordinate_component"],
                    "base_node": base_model["node_id"], "derived_node": nid,
                    "region": r, "kind": "continuous_by_region"}),
            })
            rows.append(row)
        summary["continuous_distribution"] = all_stats
        summary["continuous_by_region"] = {
            r: _continuous_summary(cont_vals[
                np.asarray([str(x) == r for x in region_vals], dtype=bool) &
                cont_valid]) for r in region_order}
    return rows, summary


# ---------------------------------------------------------------------------
# Per-fold orchestration: fit region models, consistency stats, figures
# ---------------------------------------------------------------------------
def _skip_model_entry(model, reason):
    m = dict(model)
    m["status"] = m.get("status") or "not_estimable"
    m["reason"] = reason
    return m


def generate_fold_pca_label_regions(
        fold_id, dataset, n_folds, split_hash, out_dir, args, figure_index,
        figures_skipped, scope_idx_map, scopes, train_idx, comp_results,
        node_states_all, task_info, identity_info, attr_nodes, encode_ids,
        reference_component, region_models_out, region_stats_rows_out,
        region_stats_summary_out, region_fit_indices_out):
    from domainbed.information_structure_figures import _PALETTE as PAL
    train_idx = np.asarray(train_idx, dtype=np.int64)
    cap = int(args.get("max_display_points", 5000))
    seed = int(args.get("seed", 0))
    prefix = f"fold{int(fold_id)}_" if int(n_folds) > 1 else ""
    base_req = args.get("pca_region_base_labels")
    if base_req is None:
        base_req = ["task.action", "attribute.subject"]
    base_labels = []
    for b in list(base_req):
        bid = IS.TASK_NODE_ID if str(b) in ("action", "task.action") \
            else str(b)
        if bid not in base_labels:
            base_labels.append(bid)
    if IS.TASK_NODE_ID not in base_labels:
        base_labels = [IS.TASK_NODE_ID] + base_labels
    N = int(len(task_info.get("labels", [])))
    base_info = {
        bid: _base_label_global(bid, task_info, attr_nodes, node_states_all,
                                N)
        for bid in base_labels
    }
    overlay_specs = _overlay_specs_fold(attr_nodes, encode_ids,
                                        node_states_all, args)
    overlay_settings = _build_overlay_settings(
        overlay_specs, attr_nodes, node_states_all, encode_ids, scopes,
        scope_idx_map)
    # ---- fit display-plane region models per coordinate component/base -----
    local_models = {}
    for cid in encode_ids:
        cr = comp_results.get(cid)
        if cr is None:
            continue
        pca = cr.get("pca_full") or {}
        pca_status = pca.get("status") or cr.get("pca_status")
        disp_dim = int(pca.get("display_dim") or 0)
        coords = cr.get("coords2d")
        all_idx = np.asarray(cr.get("all_indices", []), dtype=np.int64)
        if coords is not None and len(all_idx) > 0:
            train_pos = IS._positions_in_sorted(all_idx, train_idx)
            coords_train = np.asarray(coords, dtype=np.float64)[train_pos]
        else:
            coords_train = np.zeros((len(train_idx), 2), dtype=np.float64)
        for bid in base_labels:
            bi = base_info[bid]
            if not bi.get("available"):
                model = {
                    "dataset": dataset, "fold": int(fold_id),
                    "base_node": bid,
                    "coordinate_component": cid,
                    "coordinate_node": f"latent.{cid}",
                    "method": REGION_METHOD_NAME,
                    "params": {},
                    "coordinate_space": {
                        "coordinate_component": cid,
                        "coordinate_node": f"latent.{cid}",
                        "display_plane_only": True,
                        "cross_encoder_axes_aligned": False,
                    },
                    "fit_support": "source_train",
                    "fit_indices": [],
                    "fit_indices_hash": IS.hash_indices([]),
                    "fit_signature": IS._hash_obj({
                        "dataset": dataset, "fold": int(fold_id),
                        "base_node": bid, "coordinate_component": cid,
                        "status": "unavailable", "reason": bi.get("reason")}),
                    "n_fit": 0, "classes": [], "centers": [],
                    "label_colors": {}, "declared_categories": [],
                    "status": "unavailable",
                    "reason": bi.get("reason") or "base_label_unavailable",
                    "pca_status": pca_status, "split_hash": split_hash,
                }
            else:
                labels_train = np.asarray(bi["labels"], dtype=object)[
                    train_idx]
                valid_train = np.asarray(bi["valid"], dtype=bool)[train_idx]
                model = IS.fit_label_region_partition(
                    coords_train, labels_train, valid_train,
                    base_node=bid, coordinate_component=cid,
                    coordinate_node=f"latent.{cid}", fold_id=fold_id,
                    dataset=dataset, fit_sample_indices=train_idx,
                    pca_status=pca_status, pca_display_dim=disp_dim,
                    pca_reason=pca.get("reason", ""),
                    declared_categories=bi.get("declared_categories"),
                    split_hash=split_hash)
            model["coordinate_pca_dir"] = (
                os.path.relpath(cr.get("pca_dir"), out_dir)
                if cr.get("pca_dir") else None)
            model["coordinate_pca_d95"] = pca.get("d95")
            model["coordinate_pca_status"] = pca_status
            region_models_out.append(model)
            local_models[(cid, bid)] = model
            if model.get("status") == "valid":
                key = (f"fold{int(fold_id)}__{IS._safe_key(cid)}__"
                       f"{IS._safe_key(bid)}")
                region_fit_indices_out[key] = [
                    int(x) for x in model.get("fit_indices", [])]
    # ---- descriptive region consistency stats (full display supports) -----
    stats_lookup = {}
    for sc in scopes:
        scope_idx = np.asarray(scope_idx_map.get(sc, []), dtype=np.int64)
        for cid in encode_ids:
            cr = comp_results.get(cid)
            if cr is None:
                continue
            for bid in base_labels:
                model = local_models.get((cid, bid))
                if model is None:
                    continue
                bi = base_info[bid]
                if not bi.get("available"):
                    rows_b = [{
                        **{f: "" for f in CONSISTENCY_FIELDS},
                        "dataset": dataset, "fold": int(fold_id),
                        "scope": sc, "coordinate_component": cid,
                        "coordinate_node": f"latent.{cid}",
                        "base_node": bid,
                        "base_model_status": model.get("status"),
                        "region_method": REGION_METHOD_NAME,
                        "fit_support": "source_train",
                        "display_support": sc,
                        "row_kind": "region_model_skipped",
                        "status": model.get("status"),
                        "reason": model.get("reason"),
                        "is_descriptive_display_region_consistency": True,
                        "not_formal_readout_or_prediction_performance": True,
                        "not_causal_interpretation": True,
                        "not_for_cross_encoder_axis_comparison": True,
                        "fit_indices_hash": model.get("fit_indices_hash"),
                        "fit_signature": model.get("fit_signature"),
                        "split_hash": split_hash,
                        "notes": "base label node unavailable; region model "
                                 "and consistency skipped",
                    }]
                    sum_b = {
                        "dataset": dataset, "fold": int(fold_id),
                        "scope": sc, "coordinate_component": cid,
                        "base_node": bid, "status": model.get("status"),
                        "reason": model.get("reason"),
                        "row_kind": "region_model_summary",
                    }
                    region_stats_rows_out.extend(rows_b)
                    region_stats_summary_out.append(sum_b)
                    stats_lookup[(sc, cid, bid, "__base__")] = sum_b
                    continue
                rows_b, sum_b = compute_base_region_stats(
                    dataset, fold_id, sc, scope_idx, cr, model, bi,
                    split_hash)
                region_stats_rows_out.extend(rows_b)
                region_stats_summary_out.append(sum_b)
                stats_lookup[(sc, cid, bid, "__base__")] = sum_b
                if model.get("status") != "valid":
                    for sp in overlay_specs:
                        if sp["node_id"] == bid:
                            continue
                        skip_sum = {
                            "dataset": dataset, "fold": int(fold_id),
                            "scope": sc, "coordinate_component": cid,
                            "base_node": bid,
                            "coordinate_node": f"latent.{cid}",
                            "derived_node": sp["node_id"],
                            "status": "skipped",
                            "reason": f"base_region_model_{model.get('status')}:{model.get('reason')}",
                            "row_kind": "overlay_summary",
                        }
                        region_stats_summary_out.append(skip_sum)
                        stats_lookup[(sc, cid, bid, sp["node_id"])] = skip_sum
                    continue
                for sp in overlay_specs:
                    nid = sp["node_id"]
                    if nid == bid:
                        continue
                    setting = overlay_settings.get(nid, {})
                    if sp.get("kind") == "unavailable" or \
                            nid not in node_states_all:
                        state = None
                    else:
                        state = node_states_all[nid]["scope_states"].get(sc)
                    rows_o, sum_o = compute_overlay_region_stats(
                        dataset, fold_id, sc, scope_idx, cr, model, bi, sp,
                        state, setting, split_hash)
                    region_stats_rows_out.extend(rows_o)
                    region_stats_summary_out.append(sum_o)
                    stats_lookup[(sc, cid, bid, nid)] = sum_o
    # ---- figures -----------------------------------------------------------
    selection_cache = {}
    def _get_sel(cid, sc):
        key = (cid, sc)
        if key not in selection_cache:
            selection_cache[key] = _region_display_selection(
                comp_results[cid], sc, np.asarray(scope_idx_map.get(sc, []),
                                                 dtype=np.int64), cap, seed)
        return selection_cache[key]
    for sc in scopes:
        scope_idx = np.asarray(scope_idx_map.get(sc, []), dtype=np.int64)
        if len(scope_idx) == 0:
            for cid in encode_ids:
                for bid in base_labels:
                    figures_skipped.append({
                        "fold": int(fold_id), "scope": sc,
                        "kind": "pca_label_region_base", "base_node": bid,
                        "coordinate_component": cid,
                        "reason": "empty_scope_no_samples"})
            continue
        for cid in encode_ids:
            cr = comp_results.get(cid)
            if cr is None:
                continue
            is_ref = (str(cid) == str(reference_component))
            for bid in base_labels:
                model = local_models.get((cid, bid))
                if model is None:
                    continue
                if model.get("status") != "valid":
                    figures_skipped.append({
                        "fold": int(fold_id), "scope": sc,
                        "kind": "pca_label_region_base", "base_node": bid,
                        "coordinate_component": cid,
                        "reason": f"region_model_{model.get('status')}:"
                                  f"{model.get('reason')}"})
                    continue
                sel = _get_sel(cid, sc)
                if len(sel["sel_local"]) == 0:
                    figures_skipped.append({
                        "fold": int(fold_id), "scope": sc,
                        "kind": "pca_label_region_base", "base_node": bid,
                        "coordinate_component": cid,
                        "reason": "no_eligible_display_points"})
                    continue
                bi = base_info[bid]
                base_pt_labels = [
                    IS.format_label(bi["labels"][int(gi)])
                    if bi["labels"][int(gi)] is not None and
                    bool(bi["valid"][int(gi)]) else ""
                    for gi in sel["sel_global"].tolist()]
                base_pt_missing = np.asarray([
                    not (bi["labels"][int(gi)] is not None and
                         bool(bi["valid"][int(gi)]))
                    for gi in sel["sel_global"].tolist()], dtype=bool)
                xlim, ylim = _view_limits(sel["x"], sel["y"])
                sum_b = stats_lookup.get((sc, cid, bid, "__base__"), {})
                agree = sum_b.get("base_region_agreement_rate")
                purity = sum_b.get("base_region_purity")
                scope_note = (
                    "common full-field frozen-encoder PCA PC1/PC2 "
                    "(all sample-level overlays use these same display "
                    "coordinates and points)" if is_ref else
                    "component-specific encoder PCA display PC1/PC2 "
                    "(encoder-specific axes; not aligned or overlaid with "
                    "other encoders)")
                caption = (
                    f"Dataset={dataset} fold={fold_id} scope={sc} "
                    f"coordinate_component={cid} base_node={bid}; label "
                    f"regions fitted ONLY on source_train display-plane "
                    f"PC1/PC2 points (method={REGION_METHOD_NAME}, "
                    f"n_fit={model.get('n_fit')}, fit_indices_hash="
                    f"{model.get('fit_indices_hash')}, classes="
                    f"{model.get('classes')}); light tint fill + DASHED "
                    f"region boundaries; diamonds=source-train fit-support "
                    f"class centroids; displayed points are base-label "
                    f"observations from scope={sc} n_display="
                    f"{len(sel['sel_local'])} (cap={cap}, "
                    f"random_state={seed}), eligible display support n="
                    f"{sel['n_eligible']}; fit support (source_train) and "
                    f"display support ({sc}) are distinct. {scope_note}. "
                    f"Descriptive display-region consistency (full eligible "
                    f"support, not plot subsample): base agreement="
                    f"{agree}, base purity={purity}; NOT formal readout / "
                    f"prediction performance, NOT causal, and NOT a "
                    f"cross-encoder axis comparison.")
                canvas = region_overlay_panel_figure(
                    sel["x"], sel["y"], model,
                    base_point_labels=base_pt_labels,
                    base_point_missing=base_pt_missing, overlay_mode="base",
                    title=(f"Label-region background PCA ({bid}) | "
                           f"coordinate={cid} | {sc} | fold {fold_id}"),
                    caption=caption, xlabel="PC1", ylabel="PC2",
                    xlim=xlim, ylim=ylim,
                    region_colors=model.get("label_colors"))
                base_key = IS._safe_key(bid)
                if is_ref:
                    fname = (f"{prefix}pca_label_region_base_{base_key}_"
                             f"{sc}")
                else:
                    fname = (f"{prefix}pca_label_region_base_{base_key}_"
                             f"{IS._safe_key(cid)}_{sc}")
                base_path = os.path.join(out_dir, "figures", fname)
                extra = {
                    "fold": int(fold_id), "scope": sc,
                    "coordinate_component": cid,
                    "coordinate_node": f"latent.{cid}",
                    "coordinate_space": (
                        "PC1_PC2_display_plane_of_latent."
                        f"{cid}__encoder_specific_not_aligned_"
                        "across_encoders"),
                    "coordinate_pca_dir": model.get("coordinate_pca_dir"),
                    "coordinate_pca_d95": model.get("coordinate_pca_d95"),
                    "base_node": bid,
                    "region_method": REGION_METHOD_NAME,
                    "region_params": model.get("params"),
                    "fit_support": "source_train",
                    "fit_n": model.get("n_fit"),
                    "fit_indices_hash": model.get("fit_indices_hash"),
                    "fit_signature": model.get("fit_signature"),
                    "fit_centroids": model.get("centers"),
                    "region_classes": model.get("classes"),
                    "region_label_colors": model.get("label_colors"),
                    "display_support": sc,
                    "display_support_kind":
                        "full_eligible_scope_support_for_stats__"
                        "deterministic_display_subsample_for_plot",
                    "n_display_support_eligible": sel["n_eligible"],
                    "n_display": int(len(sel["sel_local"])),
                    "display_sample_indices_hash": sel["display_hash"],
                    "view_xlim": [float(v) for v in xlim],
                    "view_ylim": [float(v) for v in ylim],
                    "region_background": True,
                    "boundary_style": REGION_BOUNDARY_STYLE,
                    "region_boundary_segments": int(getattr(
                        canvas, "_region_boundary_segments", 0)),
                    "is_descriptive_display_only": True,
                    "not_formal_readout_or_prediction_performance": True,
                    "not_causal_interpretation": True,
                    "not_for_cross_encoder_axis_comparison": True,
                    "descriptive_base_region_agreement_rate": agree,
                    "descriptive_base_region_purity": purity,
                }
                FIG.save_figure(
                    canvas, base_path, figure_index,
                    "pca_label_region_base",
                    f"PCA label-region background ({bid}) on coordinate "
                    f"{cid} display plane ({sc}, fold {fold_id}); dashed "
                    f"region boundaries from source-train fit, fit centroids "
                    f"and display points clearly separated; descriptive only",
                    extra)
                # derived overlays only on common full-field reference PCA
                # coordinates (same points/view); never across encoder axes
                if not is_ref:
                    continue
                for sp in overlay_specs:
                    nid = sp["node_id"]
                    if nid == bid:
                        continue
                    setting = overlay_settings.get(nid, {})
                    okey = IS._safe_key(nid)
                    if sp.get("kind") == "unavailable" or \
                            setting.get("status") != "valid":
                        figures_skipped.append({
                            "fold": int(fold_id), "scope": sc,
                            "kind": "pca_label_region_overlay",
                            "base_node": bid, "overlay_node": nid,
                            "coordinate_component": cid,
                            "reason": setting.get("reason") or
                                      sp.get("reason") or
                                      "overlay_unavailable"})
                        continue
                    state = node_states_all[nid]["scope_states"].get(sc)
                    if state is None:
                        figures_skipped.append({
                            "fold": int(fold_id), "scope": sc,
                            "kind": "pca_label_region_overlay",
                            "base_node": bid, "overlay_node": nid,
                            "coordinate_component": cid,
                            "reason": "overlay_scope_state_missing"})
                        continue
                    sel_local = sel["sel_local"]
                    miss_count = None
                    overlay_vals = None
                    overlay_missing = None
                    overlay_cats = None
                    overlay_cols = None
                    overlay_range = None
                    ov_mode = setting["mode"]
                    if ov_mode == "continuous":
                        node = sp["node"]
                        vals_all = np.asarray(node["values"], dtype=np.float64)
                        valid_all = np.asarray(node["valid"], dtype=bool)
                        vals_sel = vals_all[sel["sel_global"]]
                        miss = ~(valid_all[sel["sel_global"]] &
                                 np.isfinite(vals_sel))
                        if bool(np.all(miss)):
                            figures_skipped.append({
                                "fold": int(fold_id), "scope": sc,
                                "kind": "pca_label_region_overlay",
                                "base_node": bid, "overlay_node": nid,
                                "coordinate_component": cid,
                                "reason": "no_finite_overlay_values_in_"
                                          "display_points"})
                            continue
                        overlay_vals = vals_sel
                        overlay_missing = miss
                        overlay_range = setting.get("continuous_range")
                        miss_count = int(miss.sum())
                        ov_mode = "continuous"
                    else:
                        labels_s = np.asarray(state["labels"], dtype=object)[
                            sel_local]
                        valid_s = np.asarray(state["valid"], dtype=bool)[
                            sel_local]
                        usable_s = valid_s & np.asarray(
                            [x is not None for x in labels_s], dtype=bool)
                        if not np.any(usable_s):
                            figures_skipped.append({
                                "fold": int(fold_id), "scope": sc,
                                "kind": "pca_label_region_overlay",
                                "base_node": bid, "overlay_node": nid,
                                "coordinate_component": cid,
                                "reason": "no_usable_overlay_labels_in_"
                                          "display_points"})
                            continue
                        miss = ~usable_s
                        overlay_vals = [
                            IS.format_label(labels_s[i])
                            if usable_s[i] else ""
                            for i in range(len(labels_s))]
                        overlay_missing = miss
                        overlay_cats = list(setting.get("categories", []))
                        for v in overlay_vals:
                            if v != "" and str(v) not in [
                                    str(c) for c in overlay_cats]:
                                overlay_cats.append(v)
                        overlay_cols = dict(setting.get("colors", {}))
                        for c in overlay_cats:
                            if str(c) not in overlay_cols:
                                overlay_cols[str(c)] = list(PAL[
                                    (len(overlay_cols) + 5) %
                                    len(PAL)])[:3]
                        miss_count = int(miss.sum())
                        ov_mode = "categorical"
                    sum_o = stats_lookup.get((sc, cid, bid, nid), {})
                    ov_agree = sum_o.get("derived_region_agreement_rate")
                    ov_purity = sum_o.get("weighted_derived_region_purity")
                    ov_mean = sum_o.get("mean_derived_region_purity")
                    caption_o = (
                        f"Dataset={dataset} fold={fold_id} scope={sc} "
                        f"coordinate_component={cid} base_node={bid} "
                        f"overlay_node={nid}; base label regions fitted on "
                        f"source_train display PC1/PC2 only "
                        f"(method={REGION_METHOD_NAME}, n_fit="
                        f"{model.get('n_fit')}, fit_indices_hash="
                        f"{model.get('fit_indices_hash')}); light tint fill + "
                        f"DASHED boundaries; diamonds=fit-support centroids; "
                        f"overlay derived quantity '{nid}' drawn as "
                        f"{ov_mode} markers on the SAME display points/view "
                        f"as the base panel (n_display={len(sel_local)}, "
                        f"cap={cap}, random_state={seed}, display hash="
                        f"{sel['display_hash']}, missing/unavailable="
                        f"{miss_count}); fit support source_train vs display "
                        f"support {sc} n_eligible={sel['n_eligible']}. "
                        f"Descriptive display-region consistency on full "
                        f"eligible support: derived_region_agreement_rate="
                        f"{ov_agree}, weighted_derived_region_purity="
                        f"{ov_purity}, mean_derived_region_purity="
                        f"{ov_mean}; NOT formal readout / prediction "
                        f"performance, NOT causal, and NOT a cross-encoder "
                        f"axis comparison.")
                    canvas_o = region_overlay_panel_figure(
                        sel["x"], sel["y"], model,
                        overlay_mode=ov_mode, overlay_values=overlay_vals,
                        overlay_categories=overlay_cats,
                        overlay_missing=overlay_missing,
                        overlay_colors=overlay_cols,
                        overlay_continuous_range=overlay_range,
                        overlay_name=nid,
                        title=(f"Base label regions ({bid}) + derived "
                               f"overlay ({nid}) | coordinate={cid} | "
                               f"{sc} | fold {fold_id}"),
                        caption=caption_o, xlabel="PC1", ylabel="PC2",
                        xlim=xlim, ylim=ylim,
                        region_colors=model.get("label_colors"))
                    opath = os.path.join(
                        out_dir, "figures",
                        f"{prefix}pca_label_region_overlay_"
                        f"{IS._safe_key(bid)}_{okey}_{sc}")
                    extra_o = dict(extra)
                    extra_o.update({
                        "overlay_node": nid,
                        "overlay_kind": sp.get("kind"),
                        "overlay_mode": ov_mode,
                        "overlay_categories": overlay_cats,
                        "overlay_colors": overlay_cols,
                        "overlay_continuous_range": overlay_range,
                        "overlay_missing_display_count": miss_count,
                        "display_sample_indices_hash": sel["display_hash"],
                        "displayed_points_identical_to_base_panel": True,
                        "view_identical_to_base_panel": True,
                        "descriptive_overlay_region_agreement_rate": ov_agree,
                        "descriptive_overlay_weighted_region_purity":
                            ov_purity,
                        "descriptive_overlay_mean_region_purity": ov_mean,
                        "region_boundary_segments": int(getattr(
                            canvas_o, "_region_boundary_segments", 0)),
                    })
                    FIG.save_figure(
                        canvas_o, opath, figure_index,
                        "pca_label_region_overlay",
                        f"Derived quantity {nid} overlaid on {bid} label-"
                        f"region background ({sc}, fold {fold_id}); same "
                        f"points/view as base panel; dashed source-train "
                        f"region boundaries; descriptive only", extra_o)
    return region_models_out
