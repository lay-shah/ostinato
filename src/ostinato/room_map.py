"""A map of a setup file, from above, to check the measurements by eye.

`python -m ostinato.robot --setup room.json --check --map room.png`. A wrong sign or a
swapped x and y is hard to see in a list of numbers and easy to see here.
"""

import itertools
import math
import textwrap

from PIL import Image, ImageDraw

from .rover import KEEP_OUT, RING, TRAVEL, backwards, plan
from .setup_file import BLIND
from .ui import AMBER, BG, BLUE, CARD, DIM, GREEN, INK, LINE, font

SIZE = 900  # px, the map's width
MARGIN = 0.8  # m of room shown beyond everything in the file
GREY = (120, 132, 144)
RED = (235, 96, 96)


def bounds(setup):
    """The part of the room to show: (left, bottom, right, top) in meters."""
    xs, ys = [setup.start.x], [setup.start.y]
    for x, y in [*setup.body.ends, *setup.markers.values()]:
        xs.append(x)
        ys.append(y)
    for a in range(0, 360, 10):  # the whole way round, as the route may take it
        x, y = setup.body.around(math.radians(a), TRAVEL)
        xs.append(x)
        ys.append(y)
    for x, y, r in setup.obstacles:
        xs += [x - r, x + r]
        ys += [y - r, y + r]
    return min(xs) - MARGIN, min(ys) - MARGIN, max(xs) + MARGIN, max(ys) + MARGIN


def draw(setup, problems=(), notes=(), run=()):
    """The map, as a PIL image. `problems` and `notes` are listed below it. `run` is a run
    log's rows, drawn as the way the rover went, by its own estimate."""
    left, bottom, right, top = bounds(setup)
    scale = SIZE / max(right - left, top - bottom)
    width, height = round((right - left) * scale), round((top - bottom) * scale)
    # Wrapped to fit across the map, about 8.5 px a character at this size.
    chars = max(40, int(width / 8.5))
    lines = [
        (part, color)
        for text, color in [(f"Problem: {p}", AMBER) for p in problems] + [(f"Note: {n}", DIM) for n in notes]
        for part in textwrap.wrap(text, chars, subsequent_indent="  ")
    ]
    if run:
        key = (
            "The run: white, the way it went by its own estimate; circles, how unsure it was "
            "(red: too unsure to drive); green dots, where it measured; orange crosses, where it was held."
        )
        lines = [(part, INK) for part in textwrap.wrap(key, chars, subsequent_indent="  ")] + lines
    image = Image.new("RGB", (width, height + 70 + 26 * len(lines)), BG)
    d = ImageDraw.Draw(image)

    def at(x, y):
        return (x - left) * scale, (top - y) * scale

    def outline(clearance, **style):
        points = [at(*setup.body.around(a, clearance)) for a in [i * math.pi / 36 for i in range(73)]]
        d.line(points, **style)

    # One meter grid, labeled along the bottom and left.
    d.rectangle((0, 0, width, height), fill=CARD)
    for x in range(math.ceil(left), math.floor(right) + 1):
        d.line([at(x, bottom), at(x, top)], fill=LINE)
        d.text((at(x, bottom)[0] + 3, height - 18), f"{x} m", font=font(13), fill=DIM)
    for y in range(math.ceil(bottom), math.floor(top) + 1):
        d.line([at(left, y), at(right, y)], fill=LINE)
        d.text((4, at(left, y)[1] - 16), f"{y} m", font=font(13), fill=DIM)

    for x, y, r in setup.obstacles:
        (x0, y0), (x1, y1) = at(x - r, y + r), at(x + r, y - r)
        d.ellipse((x0, y0, x1, y1), fill=GREY)
    outline(TRAVEL, fill=LINE, width=1)
    outline(KEEP_OUT, fill=AMBER, width=2)

    # The person: a line from head to feet, or a dot when it is not known how they lie.
    (hx, hy), (fx, fy) = setup.body.ends
    d.line([at(hx, hy), at(fx, fy)], fill=(84, 138, 190), width=max(6, round(0.35 * scale)))
    cx, cy = at(*setup.person)
    r = max(5, 0.12 * scale)
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(186, 140, 104))
    if setup.head is not None:
        x, y = at(hx + 0.3 * math.cos(setup.head), hy + 0.3 * math.sin(setup.head))
        d.text((x, y), "head", font=font(14), fill=INK, anchor="mm")

    # The planned way round, from the start through each view: red where the camera,
    # facing as the rover will, reads no marker.
    from .setup_file import visible_markers

    pan = math.radians(setup.camera.pan)
    where, points = setup.start, [(setup.start.x, setup.start.y)]
    for bearing in setup.views:
        path, _ = plan(where, setup.body, bearing, setup.obstacles)
        points += path
        where = type(where)(*path[-1], 0.0)
    pieces = []  # (a, b, length, blind) for each 0.1 m of the route
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        steps = max(1, round(math.dist((x0, y0), (x1, y1)) / 0.1))
        heading = math.atan2(y1 - y0, x1 - x0)
        if backwards(setup.person, (x0, y0), (x1, y1), pan):
            heading += math.pi  # it goes that way backwards
        for k in range(steps):
            a = (x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps)
            b = (x0 + (x1 - x0) * (k + 1) / steps, y0 + (y1 - y0) * (k + 1) / steps)
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            pieces.append((a, b, math.dist(a, b), not visible_markers(setup, *mid, heading + pan)))
    # Red only along blind stretches longer than the check notes, so short gaps do not alarm.
    i = 0
    while i < len(pieces):
        j = i
        while j < len(pieces) and pieces[j][3] == pieces[i][3]:
            j += 1
        red = pieces[i][3] and sum(p[2] for p in pieces[i:j]) > BLIND
        for a, b, _, _ in pieces[i:j]:
            d.line([at(*a), at(*b)], fill=RED if red else BLUE, width=3 if red else 2)
        i = j

    # Each view, with what its camera takes in, and a line to each marker it can read.
    from .setup_file import visible_markers

    half = math.radians(setup.camera.fov) / 2
    for i, bearing in enumerate(setup.views, 1):
        x, y = setup.body.around(bearing, RING)
        facing = math.atan2(setup.person[1] - y, setup.person[0] - x)
        for n in visible_markers(setup, x, y, facing):
            d.line([at(x, y), at(*setup.markers[n])], fill=GREEN, width=1)
        for side in (-half, half):
            end = at(x + 2.5 * math.cos(facing + side), y + 2.5 * math.sin(facing + side))
            d.line([at(x, y), end], fill=GREY)
        px, py = at(x, y)
        d.ellipse((px - 12, py - 12, px + 12, py + 12), fill=CARD, outline=BLUE, width=2)
        d.text((px, py), str(i), font=font(14), fill=BLUE, anchor="mm")

    # The start, pointing the way it faces.
    s = setup.start
    tip = at(s.x + 0.3 * math.cos(s.heading), s.y + 0.3 * math.sin(s.heading))
    back = [
        at(s.x + 0.15 * math.cos(s.heading + a), s.y + 0.15 * math.sin(s.heading + a)) for a in (2.4, -2.4)
    ]
    d.polygon([tip, *back], fill=GREEN)
    d.text((tip[0] + 6, tip[1]), "start", font=font(14), fill=GREEN)

    # Markers, with an arrow for the way their printed side faces.
    for n, (x, y) in setup.markers.items():
        mx, my = at(x, y)
        if n in setup.facings:
            a = setup.facings[n]
            d.line([(mx, my), at(x + 0.4 * math.cos(a), y + 0.4 * math.sin(a))], fill=INK, width=2)
        d.rectangle((mx - 10, my - 10, mx + 10, my + 10), fill=INK)
        d.text((mx, my), str(n), font=font(13), fill=BG, anchor="mm")

    if run:
        # Where it went, by its own estimate; a dot where it measured, a cross where it stopped,
        # and every 5 s a circle as wide as it was unsure (two standard deviations), red when
        # too unsure to drive.
        d.line([at(r["x"], r["y"]) for r in run], fill=INK, width=2)
        last = None
        for r in run:
            if "within" in r and (last is None or r["t"] - last >= 5.0):
                last = r["t"]
                x, y = at(r["x"], r["y"])
                radius = max(2.0, 2 * r["within"] * scale)
                unsure = not r.get("good", True)
                d.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), outline=RED if unsure else DIM, width=1
                )
        for r in run:
            x, y = at(r["x"], r["y"])
            if r.get("state") == "measuring":
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=GREEN)
            elif r.get("guard") not in (None, "ok", "starting") or r.get("problem"):
                d.line([(x - 5, y - 5), (x + 5, y + 5)], fill=AMBER, width=2)
                d.line([(x - 5, y + 5), (x + 5, y - 5)], fill=AMBER, width=2)
    key = "From above. Blue: the way round; red where no marker is in view for over 1 m. Orange: 1 m from the person. Grey: furniture."
    d.text((12, height + 12), key, font=font(15), fill=DIM)
    legend = "Arrows: the way each marker and the start face. Green: markers each view can read."
    d.text((12, height + 36), legend, font=font(15), fill=DIM)
    for i, (text, color) in enumerate(lines):
        d.text((12, height + 64 + 26 * i), text, font=font(15), fill=color)
    return image
