"""Assemble the paper's multi-panel figures from the per-panel PDFs written by the notebook.

The notebook draws each block of panels as its own matplotlib figure (with the panel letters
drawn by `dpsl.panel_label`); this module lays those vector PDFs out in rows on one page, so
the composite figures the paper includes (e.g. figures/clinical_trials_adjusted_labeled.pdf)
are produced by code rather than assembled by hand.

    compose_rows("figures/out.pdf", [["a.pdf"], ["b.pdf", "c.pdf"], ["d.pdf"]])

Each row is scaled uniformly (never enlarged beyond `max_scale`) so that it fits the page
width, and centered. Vector content and fonts are preserved.
"""
from pypdf import PdfReader, PdfWriter, Transformation


def _first_page(path):
    page = PdfReader(path).pages[0]
    box = page.mediabox
    return page, float(box.width), float(box.height), float(box.left), float(box.bottom)


def compose_rows(out, rows, width=940.0, hgap=12.0, vgap=14.0, max_scale=1.0, margin=4.0):
    """Lay out `rows` (lists of PDF paths) top-to-bottom on a single page of the given width.

    Returns the output path. The page height is whatever the scaled rows need."""
    pages = [[_first_page(p) for p in row] for row in rows]
    layout, y_total = [], margin
    for row in pages:
        wsum = sum(w for _, w, _, _, _ in row) + hgap * (len(row) - 1)
        s = min(max_scale, (width - 2 * margin) / wsum)
        h = max(hh for _, _, hh, _, _ in row) * s
        layout.append((s, h))
        y_total += h + vgap
    height = y_total - vgap + margin

    writer = PdfWriter()
    dest = writer.add_blank_page(width=width, height=height)
    y = height - margin
    for row, (s, h) in zip(pages, layout):
        wsum = sum(w for _, w, _, _, _ in row) * s + hgap * (len(row) - 1)
        x = (width - wsum) / 2.0
        for page, w, hh, left, bottom in row:
            # vertically center shorter panels within the row; undo any non-zero mediabox origin
            ty = y - h + (h - hh * s) / 2.0
            t = Transformation().translate(-left, -bottom).scale(s, s).translate(x, ty)
            dest.merge_transformed_page(page, t)
            x += w * s + hgap
        y -= h + vgap
    with open(out, "wb") as f:
        writer.write(f)
    return out
