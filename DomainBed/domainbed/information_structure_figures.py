"""Static figure rendering for the information-structure analysis layer.

Uses matplotlib when available is not required: the project venv does not
ship matplotlib, so a deterministic builtin backend records drawing primitives
once and renders PNG (PIL), SVG (vector primitives) and PDF (PIL raster-in-PDF).
Software versions are recorded by the analysis config.
"""
from __future__ import annotations

import math
import os

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover
    Image = ImageDraw = ImageFont = None


_FONT_CACHE = {}
_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]


def _font(size):
    size = int(max(6, min(48, size)))
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    font = None
    if ImageFont is not None:
        for path in _FONT_PATHS:
            if os.path.exists(path):
                try:
                    font = ImageFont.truetype(path, size)
                    break
                except Exception:
                    font = None
        if font is None:
            try:
                font = ImageFont.load_default()
            except Exception:
                font = None
    _FONT_CACHE[size] = font
    return font


def _safe_text(text):
    s = str(text)
    # Avoid glyph issues in minimal PIL fonts; keep ASCII and common symbols.
    out = []
    for ch in s:
        if ord(ch) < 128 or ch in "±×≥≤−μσδΔ→←":
            out.append(ch)
        else:
            out.append("?")
    return "".join(out)


def _hex(rgb):
    r, g, b = [int(max(0, min(255, round(v)))) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgb(rgb):
    return tuple(int(max(0, min(255, round(v)))) for v in rgb)


class Canvas:
    def __init__(self, width=960, height=660, background=(255, 255, 255)):
        self.width = int(width)
        self.height = int(height)
        self.background = tuple(background)
        self.prims = []

    def text(self, x, y, text, size=11, color=(20, 20, 20), anchor="la"):
        self.prims.append(("text", float(x), float(y), str(text), int(size),
                           _rgb(color), anchor))

    def vertical_text(self, x, y, text, size=10, color=(20, 20, 20),
                      spacing=None):
        sp = spacing if spacing is not None else max(size + 1, 8)
        for i, ch in enumerate(str(text)):
            self.text(x, y + i * sp, ch, size=size, color=color,
                      anchor="ma")

    def rect(self, x, y, w, h, fill=None, outline=None, width=1):
        self.prims.append(("rect", float(x), float(y), float(w), float(h),
                           None if fill is None else _rgb(fill),
                           None if outline is None else _rgb(outline),
                           float(width)))

    def line(self, x1, y1, x2, y2, color=(30, 30, 30), width=1, dash=None):
        self.prims.append(("line", float(x1), float(y1), float(x2),
                           float(y2), _rgb(color), float(width),
                           dash))

    def circle(self, x, y, r, fill=None, outline=None, shape="circle"):
        self.prims.append(("shape", float(x), float(y), float(r), shape,
                           None if fill is None else _rgb(fill),
                           None if outline is None else _rgb(outline)))

    def polygon(self, pts, fill=None, outline=None, width=1):
        self.prims.append(("polygon", [(float(x), float(y)) for x, y in pts],
                           None if fill is None else _rgb(fill),
                           None if outline is None else _rgb(outline),
                           float(width)))

    def _to_image(self):
        if Image is None:
            raise RuntimeError("PIL is not available for PNG/PDF output")
        img = Image.new("RGB", (self.width, self.height), self.background)
        draw = ImageDraw.Draw(img)
        for p in self.prims:
            kind = p[0]
            if kind == "rect":
                _, x, y, w, h, fill, outline, width = p
                draw.rectangle([x, y, x + w, y + h], fill=fill,
                               outline=outline,
                               width=max(1, int(round(width))))
            elif kind == "line":
                _, x1, y1, x2, y2, color, width, dash = p
                if dash:
                    seg_len = float(dash[0]) if isinstance(dash, (list, tuple)) \
                        else 6.0
                    _draw_dashed_line(draw, (x1, y1), (x2, y2), color,
                                      max(1, int(round(width))), seg_len)
                else:
                    draw.line([x1, y1, x2, y2], fill=color,
                              width=max(1, int(round(width))))
            elif kind == "shape":
                _, x, y, r, shape, fill, outline = p
                if shape == "circle":
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=fill,
                                 outline=outline)
                elif shape == "square":
                    draw.rectangle([x - r, y - r, x + r, y + r], fill=fill,
                                   outline=outline)
                else:  # triangle
                    draw.polygon([(x, y - r * 1.2), (x - r * 1.1, y + r),
                                  (x + r * 1.1, y + r)], fill=fill,
                                 outline=outline)
            elif kind == "polygon":
                _, pts, fill, outline, width = p
                if len(pts) >= 3:
                    draw.polygon(pts, fill=fill, outline=outline)
            elif kind == "text":
                _, x, y, text, size, color, anchor = p
                txt = _safe_text(text)
                font = _font(size)
                try:
                    bbox = draw.textbbox((0, 0), txt, font=font)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                except Exception:
                    tw, th = draw.textsize(txt, font=font)
                ax = x
                ay = y
                if "m" in anchor:
                    ax = x - tw / 2.0
                elif "r" in anchor:
                    ax = x - tw
                if anchor.endswith("a"):
                    ay = y
                elif anchor.endswith("m"):
                    ay = y - th / 2.0
                elif anchor.endswith("b"):
                    ay = y - th
                if font is not None:
                    draw.text((ax, ay), txt, fill=color, font=font)
                else:
                    draw.text((ax, ay), txt, fill=color)
        return img

    def render_png(self, path):
        img = self._to_image()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        img.save(path, "PNG")

    def render_pdf(self, path):
        img = self._to_image()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        img.save(path, "PDF", resolution=150.0)

    def render_svg(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        esc = lambda s: (str(s).replace("&", "&amp;").replace("<", "&lt;")
                         .replace(">", "&gt;"))
        out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} '
            f'{self.height}">',
            f'<rect x="0" y="0" width="{self.width}" height="{self.height}" '
            f'fill="{_hex(self.background)}"/>',
        ]
        for p in self.prims:
            kind = p[0]
            if kind == "rect":
                _, x, y, w, h, fill, outline, width = p
                out.append(
                    f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
                    f'height="{h:.2f}" fill="'
                    f'{_hex(fill) if fill else "none"}" stroke="'
                    f'{_hex(outline) if outline else "none"}" '
                    f'stroke-width="{max(0.5, width):.2f}"/>')
            elif kind == "line":
                _, x1, y1, x2, y2, color, width, dash = p
                da = ""
                if dash:
                    seg = float(dash[0]) if isinstance(dash, (list, tuple)) \
                        else 6.0
                    da = f' stroke-dasharray="{seg:.1f},{seg:.1f}"'
                out.append(
                    f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
                    f'y2="{y2:.2f}" stroke="{_hex(color)}" '
                    f'stroke-width="{max(0.5, width):.2f}"{da}/>')
            elif kind == "shape":
                _, x, y, r, shape, fill, outline = p
                f = _hex(fill) if fill else "none"
                st = _hex(outline) if outline else "none"
                if shape == "circle":
                    out.append(
                        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" '
                        f'fill="{f}" stroke="{st}" stroke-width="0.7"/>')
                elif shape == "square":
                    out.append(
                        f'<rect x="{x - r:.2f}" y="{y - r:.2f}" '
                        f'width="{2 * r:.2f}" height="{2 * r:.2f}" '
                        f'fill="{f}" stroke="{st}" stroke-width="0.7"/>')
                else:
                    pts = [(x, y - r * 1.2), (x - r * 1.1, y + r),
                           (x + r * 1.1, y + r)]
                    ps = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
                    out.append(
                        f'<polygon points="{ps}" fill="{f}" stroke="{st}" '
                        f'stroke-width="0.7"/>')
            elif kind == "polygon":
                _, pts, fill, outline, width = p
                ps = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
                out.append(
                    f'<polygon points="{ps}" fill="'
                    f'{_hex(fill) if fill else "none"}" stroke="'
                    f'{_hex(outline) if outline else "none"}" '
                    f'stroke-width="{max(0.5, width):.2f}"/>')
            elif kind == "text":
                _, x, y, text, size, color, anchor = p
                txt = esc(_safe_text(text))
                ta = {"la": "start", "ma": "middle", "ra": "end",
                      "lb": "start", "mb": "middle", "rb": "end"}.get(
                    anchor, "start")
                # SVG text y is baseline; approximate offset
                yy = y + size * 0.85
                out.append(
                    f'<text x="{x:.2f}" y="{yy:.2f}" font-family="DejaVu '
                    f'Sans, Arial, sans-serif" font-size="{size}" '
                    f'text-anchor="{ta}" fill="{_hex(color)}">{txt}</text>')
        out.append("</svg>")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(out))


def _draw_dashed_line(draw, p1, p2, color, width, seg):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length <= 0:
        return
    ux, uy = dx / length, dy / length
    t = 0.0
    while t < length:
        t2 = min(length, t + seg * 0.65)
        draw.line([x1 + ux * t, y1 + uy * t, x1 + ux * t2, y1 + uy * t2],
                  fill=color, width=width)
        t += seg


_PALETTE = [
    (31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14),
    (148, 103, 189), (23, 190, 207), (227, 119, 194), (140, 86, 75),
    (188, 189, 34), (127, 127, 127), (82, 84, 162), (196, 156, 148),
    (0, 114, 178), (213, 94, 0), (0, 158, 115), (230, 159, 0),
]


def _seq_color(t):
    """Sequential light-to-dark blue map in [0,1]."""
    t = float(max(0.0, min(1.0, t)))
    stops = [(247, 251, 255), (198, 219, 239), (158, 202, 225),
             (107, 174, 214), (66, 146, 198), (33, 113, 181),
             (8, 69, 148), (8, 48, 107)]
    pos = t * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    f = pos - i
    a, b = stops[i], stops[i + 1]
    return tuple(a[k] * (1 - f) + b[k] * f for k in range(3))


def _div_color(t):
    """Diverging blue-white-red map; t=0 white, data 0 centered."""
    t = float(max(-1.0, min(1.0, t)))
    if t >= 0:
        # white -> red
        a = (255, 255, 255)
        b = (178, 24, 43)
        f = t
    else:
        a = (255, 255, 255)
        b = (33, 102, 172)
        f = -t
    return tuple(a[k] * (1 - f) + b[k] * f for k in range(3))


def _cont_color(t):
    """Continuous spectral-like map (blue -> yellow -> red)."""
    t = float(max(0.0, min(1.0, t)))
    stops = [(44, 123, 182), (94, 180, 199), (171, 217, 164),
             (254, 224, 139), (253, 174, 97), (215, 48, 39)]
    pos = t * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    f = pos - i
    a, b = stops[i], stops[i + 1]
    return tuple(a[k] * (1 - f) + b[k] * f for k in range(3))


def _wrap_text(text, max_chars=140, max_lines=5):
    lines = []
    words = str(text).replace("\n", " ").split(" ")
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = (cur + " " + w).strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + ["... " + lines[-1][-max_chars + 10:]]
    return lines


def save_figure(canvas, base_path, figure_index, kind, caption, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(base_path)), exist_ok=True)
    paths = {}
    for ext in ("png", "svg", "pdf"):
        p = base_path + "." + ext
        if ext == "png":
            canvas.render_png(p)
        elif ext == "svg":
            canvas.render_svg(p)
        else:
            canvas.render_pdf(p)
        paths[ext] = os.path.abspath(p)
    entry = {
        "kind": kind, "base_path": os.path.abspath(base_path),
        "files": paths, "caption": caption,
        "width": canvas.width, "height": canvas.height,
        "backend": "builtin_pil_svg_pdf",
    }
    if extra:
        entry.update(extra)
    figure_index.append(entry)
    return entry


def _draw_caption(canvas, caption, y_start=None):
    if not caption:
        return
    lines = _wrap_text(caption, max_chars=int(canvas.width / 6.0),
                       max_lines=5)
    y = y_start if y_start is not None else canvas.height - 18 - \
        len(lines) * 13
    for i, line in enumerate(lines):
        canvas.text(12, y + i * 13, line, size=10, color=(70, 70, 70),
                    anchor="la")


def _axes_box(canvas, left=70, top=42, right=40, bottom=95):
    return (left, top, canvas.width - left - right,
            canvas.height - top - bottom)


def _draw_axes(canvas, box, xlim, ylim, xlabel, ylabel):
    x, y, w, h = box
    canvas.rect(x, y, w, h, fill=(252, 252, 252),
                outline=(120, 120, 120), width=1)
    xmin, xmax = xlim
    ymin, ymax = ylim
    if not np.isfinite(xmin) or not np.isfinite(xmax):
        xmin, xmax = 0.0, 1.0
    if not np.isfinite(ymin) or not np.isfinite(ymax):
        ymin, ymax = 0.0, 1.0
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0
    for i in range(5):
        fx = i / 4.0
        xx = x + fx * w
        canvas.line(xx, y, xx, y + h, color=(225, 225, 225), width=1)
        val = xmin + fx * (xmax - xmin)
        canvas.text(xx, y + h + 4, f"{val:.3g}", size=9,
                    color=(80, 80, 80), anchor="ma")
    for i in range(5):
        fy = i / 4.0
        yy = y + fy * h
        canvas.line(x, yy, x + w, yy, color=(225, 225, 225), width=1)
        val = ymax - fy * (ymax - ymin)
        canvas.text(x - 4, yy, f"{val:.3g}", size=9, color=(80, 80, 80),
                    anchor="ra")
    canvas.text(x + w / 2.0, y + h + 20, xlabel, size=11,
                color=(30, 30, 30), anchor="ma")
    canvas.vertical_text(x - 48, y + 4, ylabel, size=10,
                         color=(30, 30, 30))
    return (x, y, w, h, xmin, xmax, ymin, ymax)


def _map_point(x, y, geom):
    gx, gy, gw, gh, xmin, xmax, ymin, ymax = geom
    px = gx + (x - xmin) / (xmax - xmin) * gw
    py = gy + gh - (y - ymin) / (ymax - ymin) * gh
    return px, py


def scatter_panel_figure(
        x, y, color_values=None, color_mode="categorical",
        categories=None, color_labels=None, missing_mask=None,
        marker_groups=None, marker_labels=None,
        title="", caption="", xlabel="PC1", ylabel="PC2",
        xlim=None, ylim=None, display_1d=False, max_legend=18):
    """Draw one scatter panel with fixed points, categorical/continuous
    coloring, gray missing points, optional source_val/cross_test markers."""
    width = 1060 if color_mode == "continuous" else 960
    canvas = Canvas(width=width, height=660)
    canvas.text(20, 12, title, size=14, color=(20, 20, 20))
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if missing_mask is None:
        missing_mask = np.zeros(n, dtype=bool)
    missing_mask = np.asarray(missing_mask, dtype=bool)
    finite = np.isfinite(x) & (np.isfinite(y) | display_1d)
    if xlim is None:
        if n and np.any(finite):
            xv = x[finite]
            pad = 0.06 * max(1e-9, float(xv.max() - xv.min()))
            xlim = (float(xv.min() - pad), float(xv.max() + pad))
        else:
            xlim = (-1.0, 1.0)
    if ylim is None:
        if display_1d:
            ylim = (-0.5, 0.5)
        elif n and np.any(finite):
            yv = y[finite]
            pad = 0.06 * max(1e-9, float(yv.max() - yv.min()))
            ylim = (float(yv.min() - pad), float(yv.max() + pad))
        else:
            ylim = (-1.0, 1.0)
    box = _axes_box(canvas, left=70, top=42, right=130
                    if color_mode == "continuous" else 40, bottom=115)
    geom = _draw_axes(canvas, box, xlim, ylim,
                      xlabel, ylabel if not display_1d else
                      "1D band (PC2 unavailable)")
    # colors
    cat_map = {}
    if color_mode == "categorical":
        cats = list(categories or [])
        for i, v in enumerate(color_values if color_values is not None
                              else []):
            if not missing_mask[i] and v is not None:
                if str(v) not in cat_map and str(v) not in [str(c) for c in cats]:
                    cats.append(v)
        # canonical categories order preserved from passed categories
        seen = set()
        ordered = []
        for c in list(categories or []):
            sc = str(c)
            if sc not in seen:
                seen.add(sc)
                ordered.append(c)
        for i, v in enumerate(color_values if color_values is not None
                              else []):
            if missing_mask[i] or v is None:
                continue
            sv = str(v)
            if sv not in seen:
                seen.add(sv)
                ordered.append(v)
        for k, c in enumerate(ordered):
            cat_map[str(c)] = k
        # legend
        lx = box[0] + box[2] + 10
        ly = box[1] + 4
        for k, c in enumerate(ordered[:max_legend]):
            col = _PALETTE[k % len(_PALETTE)]
            canvas.rect(lx, ly, 10, 10, fill=col, outline=None)
            canvas.text(lx + 14, ly - 1, str(c)[:28], size=9,
                        color=(40, 40, 40))
            ly += 15
        if len(ordered) > max_legend:
            canvas.text(lx, ly, f"... +{len(ordered) - max_legend} categories",
                        size=9, color=(80, 80, 80))
            ly += 14
        n_missing = int(missing_mask.sum())
        if n_missing > 0:
            canvas.rect(lx, ly, 10, 10, fill=(175, 175, 175),
                        outline=None)
            canvas.text(lx + 14, ly - 1, f"missing/not drawn-color ({n_missing})",
                        size=9, color=(70, 70, 70))
            ly += 15
        vmin = vmax = None
    elif color_mode == "continuous":
        vals = np.asarray(color_values, dtype=np.float64)
        valid_vals = vals[~missing_mask & np.isfinite(vals)] \
            if len(vals) else np.zeros(0)
        if len(valid_vals):
            vmin = float(np.percentile(valid_vals, 1))
            vmax = float(np.percentile(valid_vals, 99))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmin = float(valid_vals.min())
                vmax = float(valid_vals.max())
                if vmax <= vmin:
                    vmax = vmin + 1.0
        else:
            vmin, vmax = 0.0, 1.0
        # colorbar
        cx = box[0] + box[2] + 18
        cy = box[1] + 10
        ch = max(80, box[3] - 40)
        cw = 16
        steps = 80
        for i in range(steps):
            t = 1.0 - i / (steps - 1.0)
            canvas.rect(cx, cy + i * ch / steps, cw, ch / steps + 1,
                        fill=_cont_color(t), outline=None)
        canvas.rect(cx, cy, cw, ch, fill=None, outline=(100, 100, 100),
                    width=1)
        canvas.text(cx + cw + 5, cy - 2, f"{vmax:.4g}", size=9,
                    color=(50, 50, 50))
        canvas.text(cx + cw + 5, cy + ch - 8, f"{vmin:.4g}", size=9,
                    color=(50, 50, 50))
        n_missing = int(missing_mask.sum())
        if n_missing > 0:
            canvas.rect(cx, cy + ch + 16, 12, 12, fill=(175, 175, 175),
                        outline=None)
            canvas.text(cx, cy + ch + 31,
                        f"gray: unavailable ({n_missing})", size=9,
                        color=(70, 70, 70))
    else:
        vmin = vmax = None
        n_missing = int(missing_mask.sum())
    # markers legend
    mg = None if marker_groups is None else np.asarray(marker_groups)
    if mg is not None and len(np.unique(mg)) > 1:
        ml = marker_labels or [f"group{g}" for g in np.unique(mg)]
        lx = box[0] + 8
        ly = box[1] + box[3] - 18 * len(np.unique(mg))
        for gi, g in enumerate(np.unique(mg)):
            shape = ["circle", "triangle", "square"][int(g) % 3]
            canvas.circle(lx + 5, ly + 5, 4,
                          fill=(90, 90, 90), shape=shape)
            lbl = ml[int(g)] if int(g) < len(ml) else str(g)
            canvas.text(lx + 14, ly, str(lbl), size=9, color=(60, 60, 60))
            ly += 18
    # draw points
    idx_order = np.argsort(missing_mask.astype(int))  # color points first
    for i in idx_order.tolist():
        if not finite[i]:
            continue
        xx = float(x[i])
        yy = float(y[i]) if not display_1d else 0.0
        px, py = _map_point(xx, yy, geom)
        if missing_mask[i]:
            col = (175, 175, 175)
        elif color_mode == "categorical":
            v = color_values[i] if color_values is not None else None
            k = cat_map.get(str(v), 0)
            col = _PALETTE[k % len(_PALETTE)]
        elif color_mode == "continuous":
            v = float(color_values[i]) if np.isfinite(color_values[i]) \
                else vmin
            t = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
            col = _cont_color(t)
        else:
            col = (60, 60, 100)
        shape = "circle"
        if mg is not None and len(mg) > i:
            shape = ["circle", "triangle", "square"][int(mg[i]) % 3]
        r = 3.0 if len(x) <= 1200 else 2.2
        canvas.circle(px, py, r, fill=col, outline=None, shape=shape)
    _draw_caption(canvas, caption)
    return canvas


def heatmap_figure(matrix, row_labels, col_labels, title, caption="",
                   diverging=False, value_range=None, annotate=True,
                   fmt="{:.3f}", row_title="", col_title=""):
    matrix = [[None if v is None else float(v) for v in row]
              for row in matrix]
    nr = len(matrix)
    nc = len(matrix[0]) if nr else 0
    left = 150
    top = 70
    right = 120 if (nr or nc) else 60
    bottom = 150
    cell = 46
    width = max(720, left + nc * cell + right + 20)
    height = max(520, top + nr * cell + bottom + 20)
    canvas = Canvas(width=width, height=height)
    canvas.text(16, 12, title, size=14, color=(20, 20, 20))
    values = [v for row in matrix for v in row if v is not None]
    if value_range is not None:
        vmin, vmax = value_range
    elif diverging:
        m = max([abs(v) for v in values] + [0.0])
        if m <= 0:
            m = 1.0
        vmin, vmax = -m, m
    else:
        vmin = min(values) if values else 0.0
        vmax = max(values) if values else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
    cell_map = {}
    for r in range(nr):
        for c in range(nc):
            x = left + c * cell
            y = top + r * cell
            v = matrix[r][c]
            if v is None or not np.isfinite(v):
                col = (200, 200, 200)
                txt = "NA"
            else:
                if diverging:
                    t = v / (vmax if vmax else 1.0)
                    col = _div_color(t)
                else:
                    t = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                    col = _seq_color(t)
                txt = fmt.format(v)
            canvas.rect(x, y, cell, cell, fill=col,
                        outline=(255, 255, 255), width=1)
            if annotate and cell >= 34 and nr * nc <= 400:
                canvas.text(x + cell / 2.0, y + cell / 2.0 - 5,
                            txt[:7], size=8,
                            color=(10, 10, 10) if (v is None or not
                                                   (diverging and
                                                    abs(v) > 0.65 * vmax))
                            else (255, 255, 255),
                            anchor="ma")
    # labels
    for r in range(nr):
        canvas.text(left - 6, top + r * cell + cell / 2.0 - 5,
                    str(row_labels[r])[:26], size=9, color=(30, 30, 30),
                    anchor="ra")
    for c in range(nc):
        x = left + c * cell + cell / 2.0
        canvas.vertical_text(x, top - 6 - min(8, len(str(
            col_labels[c])) // 2) * 8, str(col_labels[c])[:24], size=8,
            color=(30, 30, 30), spacing=8)
    if row_title:
        canvas.text(8, top - 20, row_title, size=10, color=(50, 50, 50))
    if col_title:
        canvas.text(left, top - 62, col_title, size=10, color=(50, 50, 50))
    # colorbar
    cx = left + nc * cell + 20
    cy = top
    ch = max(80, min(nr * cell, 260))
    cw = 16
    steps = 64
    for i in range(steps):
        t = 1.0 - i / (steps - 1.0)
        col = _div_color(t) if diverging else _seq_color(t)
        canvas.rect(cx, cy + i * ch / steps, cw, ch / steps + 1,
                    fill=col, outline=None)
    canvas.rect(cx, cy, cw, ch, fill=None, outline=(100, 100, 100), width=1)
    canvas.text(cx + cw + 4, cy - 2, f"{vmax:.3g}", size=9,
                color=(40, 40, 40))
    canvas.text(cx + cw + 4, cy + ch - 8, f"{vmin:.3g}", size=9,
                color=(40, 40, 40))
    if diverging:
        canvas.text(cx + cw + 4, cy + ch / 2.0, "0", size=9,
                    color=(40, 40, 40))
    # not estimable swatch
    if any(v is None for row in matrix for v in row):
        canvas.rect(cx, cy + ch + 16, 12, 12, fill=(200, 200, 200),
                    outline=None)
        canvas.text(cx - 2, cy + ch + 30, "gray: not estimable",
                    size=9, color=(70, 70, 70))
    _draw_caption(canvas, caption)
    return canvas


def multi_bar_figure(panels, title, caption=""):
    """Draw a grid of small horizontal/vertical bar panels.

    panels: list of dicts {title, labels:[...], values:[...], ylabel, colors}
    """
    n_panels = max(1, len(panels))
    cols = 2 if n_panels > 1 else 1
    rows = int(math.ceil(n_panels / float(cols)))
    width = 1100
    height = max(480, 280 * rows + 80)
    canvas = Canvas(width=width, height=height)
    canvas.text(16, 12, title, size=14, color=(20, 20, 20))
    pw = (width - 40) / cols
    ph = (height - 95) / rows
    for pi, panel in enumerate(panels):
        r = pi // cols
        c = pi % cols
        ox = 20 + c * pw
        oy = 42 + r * ph
        cx, cy = ox + 55, oy + 22
        cwid, chei = pw - 85, ph - 70
        canvas.rect(cx, cy, cwid, chei, fill=(252, 252, 252),
                    outline=(140, 140, 140), width=1)
        canvas.text(ox + 10, oy + 4, str(panel.get("title", "")), size=11,
                    color=(20, 20, 20))
        labels = list(panel.get("labels", []))
        values = [None if v is None else float(v) for v in
                  panel.get("values", [])]
        colors = panel.get("colors") or []
        if not values:
            canvas.text(cx + 8, cy + 12, "no data / not supplied",
                        size=10, color=(100, 100, 100))
            continue
        vals_f = [v for v in values if v is not None and np.isfinite(v)]
        if not vals_f:
            canvas.text(cx + 8, cy + 12, "no finite values", size=10,
                        color=(100, 100, 100))
            continue
        vmin = min(vals_f + [0.0])
        vmax = max(vals_f + [0.0])
        if vmax <= vmin:
            vmax = vmin + 1.0
        # horizontal bars (one per item)
        nb = len(values)
        row_h = min(26.0, max(10.0, chei / max(1, nb + 1)))
        pad = 6
        zero_x = cx + pad + (0.0 - vmin) / (vmax - vmin) * (cwid - 2 * pad)
        canvas.line(zero_x, cy + 4, zero_x, cy + chei - 4,
                    color=(80, 80, 80), width=1)
        for i, (lbl, v) in enumerate(zip(labels, values)):
            yy = cy + 6 + i * row_h
            if v is None or not np.isfinite(v):
                canvas.text(cx + 6, yy, f"{str(lbl)[:18]}: NA", size=8,
                            color=(110, 110, 110))
                continue
            x_end = cx + pad + (v - vmin) / (vmax - vmin) * (cwid - 2 * pad)
            col = colors[i % len(colors)] if colors else \
                ((44, 127, 184) if v >= 0 else (214, 39, 40))
            canvas.rect(min(zero_x, x_end), yy, abs(x_end - zero_x),
                        max(6, row_h - 4), fill=col, outline=None)
            canvas.text(cx + cwid - 4, yy, f"{v:.3g}", size=8,
                        color=(30, 30, 30), anchor="ra")
            canvas.text(cx + 4, yy - 2, str(lbl)[:22], size=8,
                        color=(40, 40, 40))
        # ticks min/max
        canvas.text(cx + pad, cy + chei + 4, f"{vmin:.3g}", size=8,
                    color=(80, 80, 80))
        canvas.text(cx + cwid - pad, cy + chei + 4, f"{vmax:.3g}", size=8,
                    color=(80, 80, 80), anchor="ra")
        ylabel = panel.get("ylabel")
        if ylabel:
            canvas.text(cx + cwid / 2.0, cy + chei + 18, str(ylabel),
                        size=9, color=(50, 50, 50), anchor="ma")
    _draw_caption(canvas, caption)
    return canvas


def relation_plane_figure(points, title, caption=""):
    """points: list of dicts {name, x(C_i->j), y(C_j->i), n_pair, involves_task}
    """
    canvas = Canvas(width=920, height=680)
    canvas.text(20, 12, title, size=14, color=(20, 20, 20))
    pts = [p for p in points
           if p.get("x") is not None and p.get("y") is not None and
           np.isfinite(p.get("x")) and np.isfinite(p.get("y"))]
    if pts:
        xs = [float(p["x"]) for p in pts]
        ys = [float(p["y"]) for p in pts]
        pad = 0.12
        xr = max(0.1, max(xs) - min(xs))
        yr = max(0.1, max(ys) - min(ys))
        xlim = (min(xs) - pad * xr, max(xs) + pad * xr)
        ylim = (min(ys) - pad * yr, max(ys) + pad * yr)
    else:
        xlim = (0.0, 1.5)
        ylim = (0.0, 1.5)
    box = _axes_box(canvas, left=75, top=42, right=50, bottom=120)
    geom = _draw_axes(canvas, box, xlim, ylim,
                      "C(i->j) = F(i->j) - E_perm[F(i->j)]",
                      "C(j->i)")
    for p in pts:
        px, py = _map_point(float(p["x"]), float(p["y"]), geom)
        col = (214, 39, 40) if p.get("involves_task") else (31, 119, 180)
        canvas.circle(px, py, 4.5, fill=col, outline=None)
        lbl = f"{p.get('name', '')} (n={p.get('n_pair')})"
        canvas.text(px + 6, py - 6, lbl[:46], size=8, color=(50, 50, 50))
    # zero reference lines (not an equivalence region)
    if xlim[0] < 0 < xlim[1]:
        px, _ = _map_point(0.0, ylim[0], geom)
        canvas.line(px, box[1], px, box[1] + box[3], color=(180, 180, 180),
                    width=1, dash=[5])
    if ylim[0] < 0 < ylim[1]:
        _, py = _map_point(xlim[0], 0.0, geom)
        canvas.line(box[0], py, box[0] + box[2], py,
                    color=(180, 180, 180), width=1, dash=[5])
    lx = box[0] + box[2] - 230
    ly = box[1] + 8
    canvas.circle(lx, ly + 5, 4, fill=(214, 39, 40), outline=None)
    canvas.text(lx + 12, ly, "pair involves task.action", size=9,
                color=(60, 60, 60))
    canvas.circle(lx, ly + 22, 4, fill=(31, 119, 180), outline=None)
    canvas.text(lx + 12, ly + 17, "other node pair", size=9,
                color=(60, 60, 60))
    _draw_caption(canvas, caption)
    return canvas


def graph_figure(nodes, edges, title, caption="", layout="circle"):
    """nodes: [{id,label,group}]; edges: [{source,target,kind,weight,label}]
    where kind in formula/recovery/statistical/state."""
    canvas = Canvas(width=1050, height=720)
    canvas.text(20, 12, title, size=14, color=(20, 20, 20))
    cx, cy = 390, 380
    r = 250
    pos = {}
    n = len(nodes)
    for i, nd in enumerate(nodes):
        ang = 2 * math.pi * i / max(1, n) - math.pi / 2.0
        if layout == "circle":
            pos[nd["id"]] = (cx + r * math.cos(ang), cy + r * math.sin(ang))
    col_kind = {
        "formula": (44, 160, 44),
        "formula_physical_recovery": (44, 160, 44),
        "formula_from_artifact": (44, 160, 44),
        "recovery": (255, 127, 14),
        "encoded_recovery": (255, 127, 14),
        "encoded_recovery_before_after": (255, 127, 14),
        "treatment_restoration": (148, 103, 189),
        "statistical": (31, 119, 180),
        "statistical_relation": (31, 119, 180),
        "state": (127, 127, 127),
    }
    dash_kind = {
        "formula": [8], "formula_physical_recovery": [8],
        "formula_from_artifact": [8],
        "recovery": [4], "encoded_recovery": [4],
        "encoded_recovery_before_after": [4],
        "treatment_restoration": [3],
        "statistical": None, "statistical_relation": None,
    }
    kind_counts = {}
    drawn_edges = []
    # statistical edges drawn first (lighter), then formula/recovery on top
    order = sorted(edges, key=lambda e: 1 if str(
        e.get("kind", "")).startswith("statistical") else 0)
    for e in order:
        s = e.get("source")
        t = e.get("target")
        if s not in pos or t not in pos or s == t:
            continue
        kind = str(e.get("kind", "statistical"))
        col = col_kind.get(kind, (31, 119, 180))
        x1, y1 = pos[s]
        x2, y2 = pos[t]
        # shorten line to node boundary
        dx, dy = x2 - x1, y2 - y1
        L = max(1e-9, math.hypot(dx, dy))
        x1s, y1s = x1 + dx / L * 16, y1 + dy / L * 16
        x2s, y2s = x2 - dx / L * 22, y2 - dy / L * 22
        width = 1.2
        if kind.startswith("statistical"):
            w = e.get("weight")
            width = 1.5 + 2.0 * min(1.0, max(0.0, float(w or 0.0)))
        canvas.line(x1s, y1s, x2s, y2s, color=col, width=width,
                    dash=dash_kind.get(kind, None))
        # arrow head small triangle
        ang = math.atan2(dy, dx)
        ah = 7.0
        p1 = (x2s, y2s)
        p2 = (x2s - ah * math.cos(ang) + ah * 0.45 * math.sin(ang),
              y2s - ah * math.sin(ang) - ah * 0.45 * math.cos(ang))
        p3 = (x2s - ah * math.cos(ang) - ah * 0.45 * math.sin(ang),
              y2s - ah * math.sin(ang) + ah * 0.45 * math.cos(ang))
        canvas.polygon([p1, p2, p3], fill=col, outline=None)
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        drawn_edges.append(e)
    # draw nodes
    for nd in nodes:
        if nd["id"] not in pos:
            continue
        x, y = pos[nd["id"]]
        group = nd.get("group", "node")
        if group == "task":
            fill = (214, 39, 40)
        elif group == "attribute":
            fill = (255, 127, 14)
        elif group == "missing":
            fill = (170, 170, 170)
        else:
            fill = (31, 119, 180)
        canvas.circle(x, y, 15 if group == "task" else 12, fill=fill,
                      outline=(30, 30, 30))
        canvas.text(x, y + (18 if group == "task" else 15),
                    str(nd.get("label", nd["id"]))[:34], size=9,
                    color=(20, 20, 20), anchor="ma")
    # legend
    lx = 760
    ly = 60
    canvas.text(lx, ly - 20, "edge source (legend)", size=11,
                color=(20, 20, 20))
    for kind, label, dash in (
            ("statistical", "statistical C>0 (cropped per target)",
             None),
            ("formula", "formula / registered definition", [8]),
            ("recovery", "encoded recovery artifact", [4]),
            ("treatment_restoration", "treatment restoration", [3])):
        col = col_kind.get(kind)
        canvas.line(lx, ly + 7, lx + 34, ly + 7, color=col, width=2,
                    dash=dash)
        cnt = kind_counts.get(kind, 0)
        if kind == "formula":
            cnt = sum(v for k, v in kind_counts.items()
                      if k.startswith("formula"))
        if kind == "recovery":
            cnt = sum(v for k, v in kind_counts.items()
                      if "recovery" in k)
        canvas.text(lx + 40, ly, f"{label} [{cnt}]", size=9,
                    color=(50, 50, 50))
        ly += 24
    canvas.text(lx, ly + 6, "node colors:", size=10, color=(20, 20, 20))
    for i, (lbl, col) in enumerate((
            ("task.action (always kept)", (214, 39, 40)),
            ("latent component", (31, 119, 180)),
            ("attribute", (255, 127, 14)),
            ("unavailable/skipped", (170, 170, 170)))):
        canvas.circle(lx + 6, ly + 30 + i * 20, 6, fill=col, outline=None)
        canvas.text(lx + 16, ly + 24 + i * 20, lbl, size=9,
                    color=(50, 50, 50))
    _draw_caption(canvas, caption)
    return canvas, drawn_edges
