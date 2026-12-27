"""Helper: draw 2-D trajectories and points as an SVG file. Open it in a browser."""


def draw(path_file, trajectories, points, extent=3.2, size=600):
    """trajectories: list of lists of (x, y). points: list of (x, y)."""
    def place(p):
        return f"{(p[0] / extent + 1) * size / 2:.1f},{(1 - p[1] / extent) * size / 2:.1f}"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" style="background:white">']
    for x, y in map(lambda p: place(p).split(","), points):
        out.append(f'<circle cx="{x}" cy="{y}" r="1.5" fill="#bbbbbb"/>')
    for line in trajectories:
        out.append(f'<polyline points="{" ".join(place(p) for p in line)}" fill="none" stroke="#1f5fa8" stroke-width="1"/>')
        x, y = place(line[-1]).split(",")
        out.append(f'<circle cx="{x}" cy="{y}" r="2.5" fill="#c0392b"/>')
    path_file.write_text("\n".join(out + ["</svg>"]), encoding="utf-8")
