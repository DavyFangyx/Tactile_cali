"""Light-background insole viewer for self, UnderPressure, MovePort and Step2Motion.

Examples:
    python results_display/scripts/d_test3_contact.py --preview-layouts
    python results_display/scripts/d_test3_contact.py --dataset self --frame 5
    python results_display/scripts/d_test3_contact.py --dataset moveport --gif --max-frames 60 --stride 4
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.path import Path as PolygonPath
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "DomainBed"))
LAYOUT = ROOT / "data/selfcollected/tactile_config/foot_sensor_layout"
NAMES = {"self": "Self-collected", "underpressure": "UnderPressure",
         "moveport": "MovePort", "step2motion": "Step2Motion"}
CMAP = plt.get_cmap("YlOrRd").copy()
CMAP.set_bad("#d5dce3")


def read_xy(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r["norm_x"]), float(r["norm_y"])] for r in rows])


def outline_width(outline, y):
    a, b = outline, np.roll(outline, -1, axis=0)
    crosses = ((a[:, 1] <= y) & (b[:, 1] > y)) | ((b[:, 1] <= y) & (a[:, 1] > y))
    a, b = a[crosses], b[crosses]
    hits = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    if len(hits) < 2:
        raise ValueError("No insole cross-section at this display height")
    return float(hits.min()), float(hits.max())


def fit_display_points(points, source_outline, target_outline):
    """Map relative cross-section positions into the shared display outline."""
    result = np.array(points, copy=True)
    sy0, sy1 = source_outline[:, 1].min(), source_outline[:, 1].max()
    ty0, ty1 = target_outline[:, 1].min(), target_outline[:, 1].max()
    for i, (x, y) in enumerate(points):
        sl, sr = outline_width(source_outline, y)
        yy = ty0 + (y - sy0) / (sy1 - sy0) * (ty1 - ty0)
        tl, tr = outline_width(target_outline, yy)
        relative_x = np.clip((x - sl) / (sr - sl), 0, 1)
        result[i] = (tl + (.10 + .80 * relative_x) * (tr - tl), yy)
    return result


def geometry(dataset):
    outlines = [read_xy(LAYOUT / f"{side}foot_curve.csv")
                for side in ("left", "right")]
    if dataset == "self":
        points = [read_xy(LAYOUT / f"{side}foot_dots.csv")
                  for side in ("left", "right")]
    elif dataset in ("underpressure", "step2motion"):
        with np.load(ROOT / "config/underpressure/layout_arrays.npz") as z:
            # Cached coordinates are (AP, ML); display coordinates are (x=ML,y=AP).
            coords = z["coords"].reshape(2, 16, 2)
        with (ROOT / "config/underpressure/layout.json").open() as f:
            layout = json.load(f)
        points = [
            fit_display_points(c[:, ::-1], np.asarray(layout[f"{side}_outline_xy"]),
                               outlines[i])
            for i, (c, side) in enumerate(zip(coords, ("left", "right")))]
    else:
        return None, None
    return points, outlines


def load_sequence(dataset, session=None, source=None):
    if dataset == "step2motion":
        import pandas as pd
        paths = ([Path(source)] if source else
                 sorted((ROOT / "data/step2motion/data").glob("*/*.txt")))
        if session:
            paths = [p for p in paths if session in str(p)]
        if not paths:
            raise ValueError("No matching Step2Motion recording")
        path = paths[0]
        # time | left 25 channels | right 25 channels; pressure is first 16 per side.
        cols = [0] + list(range(1, 17)) + list(range(26, 42))
        table = pd.read_csv(path, sep="\t", comment="#", header=None,
                            usecols=cols, dtype=np.float32)
        raw = table.to_numpy()
        times = raw[:, 0].astype(float)
        field = raw[:, 1:].reshape(-1, 2, 1, 16)
        return field, np.isfinite(field), times, path.stem, "N/cm²"

    from domainbed import tactile_sequence_data as data
    from domainbed import tactile_sequence_static_reference as refs
    ds = {"self": "TactileSelfAction", "underpressure": "TactileUnderPressureAction",
          "moveport": "TactileMovePortAction"}[dataset]
    records = [r for r in refs.enumerate_sequence_records(ds)
               if r["is_task_instance"] and r["scanned"]]
    if session:
        records = [r for r in records if session in r["instance_id"]]
    if source:
        records = [r for r in records if Path(source).resolve() in
                   (Path(r["source_path"]).resolve(), Path(r["source_path"]).resolve().parent)]
    if not records:
        raise ValueError(f"No matching {dataset} recording")
    item = records[0]
    loaded = data.load_native_sequence(item["record"], str(ROOT))
    x, valid = loaded["X"], loaded["V"]
    times = np.arange(len(x)) / float(loaded["meta"]["native_hz"])
    unit = {"self": "ADC", "underpressure": "N/cell", "moveport": "psi proxy"}[dataset]
    return x, valid, times, item["instance_id"], unit


def color_scale(x, valid, percentile, vmax):
    positive = np.asarray(x)[np.asarray(valid) & np.isfinite(x) & (x > 0)]
    upper = float(vmax) if vmax is not None else (
        float(np.percentile(positive, percentile)) if positive.size else 1.0)
    if not np.isfinite(upper) or upper <= 0:
        raise ValueError("vmax must be finite and positive")
    return upper


def make_mapper(points, outline):
    xx, yy = np.meshgrid(np.linspace(0, 1, 140), np.linspace(1, 0, 400))
    query = np.column_stack([xx.ravel(), yy.ravel()])
    index = cKDTree(points).query(query)[1].reshape(xx.shape)
    inside = PolygonPath(outline).contains_points(query).reshape(xx.shape)
    return index, inside


def draw_foot(ax, values, valid, dataset, side, norm, geo, mapper, indices):
    ax.clear()
    ax.set_facecolor("#ffffff")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    values = np.asarray(values).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    display = np.ma.array(np.maximum(values, 0), mask=~valid)
    if dataset == "moveport":
        # Native [11,31]; transpose for a tall display, without changing channel order.
        ax.imshow(display.reshape(11, 31).T, origin="lower", aspect="equal",
                  extent=(0, 11, 0, 31), cmap=CMAP, norm=norm, interpolation="nearest")
        for x in range(12):
            ax.axvline(x, color="#c7bca5", lw=.2, alpha=.6)
        for y in range(32):
            ax.axhline(y, color="#c7bca5", lw=.2, alpha=.6)
        ax.set_xlim(-.8, 11.8)
        ax.set_ylim(-1, 32)
    else:
        points, outlines = geo
        xy, outline = points[side], outlines[side]
        index, inside = mapper[side]
        pixels = CMAP(norm(np.maximum(values[index], 0)))
        pixels[~valid[index]] = matplotlib.colors.to_rgba("#d5dce3")
        pixels[..., 3] = inside.astype(float)
        # Zero pressure is an off-white surface, rather than a dark background.
        pixels[inside & valid[index] & (values[index] <= 0), :3] = (1., .99, .96)
        ax.imshow(pixels, extent=(0, 1, 0, 1), origin="upper", interpolation="nearest")
        ax.add_patch(Polygon(outline, closed=True, fill=False, edgecolor="#566572", lw=1.5))
        ax.scatter(xy[:, 0], xy[:, 1], s=8, color="#52616b", alpha=.6, linewidths=0)
        if indices:
            for i, (x, y) in enumerate(xy):
                ax.text(x, y, str(i + 1), fontsize=6, ha="center", va="bottom", color="#243644")
        ax.set_xlim(-.07, 1.07)
        ax.set_ylim(-.03, 1.04)
        ax.set_aspect(2.8)
    total = float(values[valid].sum())
    ax.set_title(("Left" if side == 0 else "Right") + f"\nSum {total:.2f}",
                 fontsize=10, color="#263746")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(NAMES), default="self")
    parser.add_argument("--session", help="Recording ID substring")
    parser.add_argument("--source", type=Path, help="Recording file (or self recording directory)")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--vmax", type=float, help="Fixed display maximum in the dataset's units")
    parser.add_argument("--percentile", type=float, default=98)
    parser.add_argument("--gamma", type=float, default=.65, help="Values below 1 reveal low pressures")
    parser.add_argument("--show-indices", action="store_true")
    parser.add_argument("--preview-layouts", action="store_true")
    args = parser.parse_args(argv)
    if not (0 < args.percentile <= 100 and args.gamma > 0 and
            args.stride > 0 and args.max_frames > 0 and args.frame >= 0):
        parser.error("Invalid percentile, gamma, stride, frame or max-frames")
    datasets = list(NAMES) if args.preview_layouts else [args.dataset]
    fig, axes = plt.subplots(1, 2 * len(datasets), figsize=(5.4 * len(datasets), 6.2),
                             facecolor="#f5f8fb", squeeze=False)
    fig.subplots_adjust(left=.025, right=.97, bottom=.13, top=.82, wspace=.5)
    loaded = []
    for j, ds in enumerate(datasets):
        x, valid, times, name, unit = load_sequence(
            ds, None if args.preview_layouts else args.session,
            None if args.preview_layouts else args.source)
        upper = color_scale(x, valid, args.percentile, args.vmax)
        norm = PowerNorm(args.gamma, vmin=0, vmax=upper, clip=True)
        geo = geometry(ds)
        mapper = None if ds == "moveport" else [
            make_mapper(geo[0][side], geo[1][side]) for side in range(2)]
        frame = min(args.frame, len(x) - 1)
        if args.preview_layouts:
            usable = np.flatnonzero(valid.reshape(len(x), 2, -1).any(2).all(1))
            if len(usable):
                frame = max(frame, int(usable[0]))
        loaded.append((ds, x, valid, times, name, norm, geo, mapper, frame))
        cax = fig.add_axes([j / len(datasets) + .10 / len(datasets), .075,
                            .77 / len(datasets), .018])
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax,
                     orientation="horizontal").set_label(f"{unit}  |  fixed display range", fontsize=8)
    titles = [fig.text((j + .5) / len(datasets), .965, "", ha="center", va="top",
                       fontsize=11, color="#263746") for j in range(len(datasets))]

    def draw(frame_number=None):
        for j, (ds, x, valid, times, name, norm, geo, mapper, first) in enumerate(loaded):
            i = first if frame_number is None else frame_number
            for side in range(2):
                draw_foot(axes[0, 2 * j + side], x[i, side], valid[i, side],
                          ds, side, norm, geo, mapper, args.show_indices)
            note = {"self": "48 native positions/foot", "underpressure": "16 template positions/foot",
                    "moveport": "11 x 31 native grid/foot",
                    "step2motion": "16 Moticon positions/foot\n(template approximation)"}[ds]
            titles[j].set_text(f"{NAMES[ds]}\n{note}\nt={times[i]:.2f}s")
        fig.canvas.draw()

    suffix = ".gif" if args.gif and not args.preview_layouts else ".png"
    out_dir = ROOT / "results_display" / "scripts" / "outputs"
    out = args.out or out_dir / ("tactile_layouts" if args.preview_layouts
                                 else "tactile_" + args.dataset)
    if out.suffix.lower() != suffix:
        out = out.with_suffix(suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".gif":
        x, times = loaded[0][1], loaded[0][3]
        frames = []
        ids = list(range(loaded[0][-1], len(x), args.stride))[:args.max_frames]
        for i in ids:
            draw(i)
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        dt = float(np.median(np.diff(times))) if len(times) > 1 else .05
        frames[0].save(out, save_all=True, append_images=frames[1:], loop=0,
                       duration=max(20, round(1000 * args.stride * dt)))
    else:
        draw()
        fig.savefig(out, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
