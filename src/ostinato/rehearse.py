"""Rehearse a room before any rover exists: stand a webcam where the rover would, at
the start and each view, and compare what it sees with the setup file.
`python -m ostinato.robot --setup room.json --rehearse all`. Nothing moves.
"""

import math
import time
from collections import deque

import numpy as np

from .localize import GOOD, find_markers, ground, place, wrong_size
from .rover import CHEST_HEIGHT, MOVED, Pose, clearance, wrap
from .setup_file import marker_reach, view_pose
from .shake import Steadiness

MARKER_OFF = 0.1  # m: a marker seen further than this from where the file says is shown where it seems
# The middle of the chest, the setup file's (0, 0), as a share of the way from the middle of
# the shoulders to the middle of the hips: about 0.12 m below the shoulders of an adult whose
# hips are 0.5 m below them. Halfway, the middle of the torso, is near the navel instead.
CHEST_SHARE = 0.25


def typical(recent):
    """The middle, coordinate by coordinate, of recent (chest, axis) pairs from a pose model,
    so that a wild guess in fewer than half the pictures moves nothing: (chest, axis), each
    None without any."""
    chests = [c for c, _ in recent if c is not None]
    axes = [a for _, a in recent if a is not None]
    chest = tuple(map(float, np.median(chests, axis=0))) if chests else None
    axis = tuple(tuple(map(float, end)) for end in np.median(axes, axis=0)) if axes else None
    return chest, axis


def torso(points):
    """From a pose's four points in pixels, both shoulders and then both hips, return
    (chest, axis): the middle of the chest, and (shoulders, hips), each the middle of the two."""
    shoulders, hips = np.mean(points[:2], axis=0), np.mean(points[2:], axis=0)
    chest = shoulders + CHEST_SHARE * (hips - shoulders)
    return tuple(map(float, chest)), (tuple(map(float, shoulders)), tuple(map(float, hips)))


def fix_from_markers(setup, guess, sightings):
    """Where the camera must be, from two or more marker sightings, as a Pose: the best fit
    near `guess`. None with fewer than two, or if it does not settle."""
    known = [s for s in sightings if s.marker in setup.markers]
    if len(known) < 2:
        return None
    x = np.array([guess.x, guess.y, guess.heading], float)

    def residuals(v):
        out = []
        for s in known:
            mx, my = setup.markers[s.marker]
            out.append(s.distance - math.dist((v[0], v[1]), (mx, my)))
            out.append(wrap(s.bearing - (math.atan2(my - v[1], mx - v[0]) - v[2])))
        return np.array(out)

    for _ in range(20):
        r = residuals(x)
        jacobian = np.column_stack([(residuals(x + d) - r) / 1e-6 for d in np.eye(3) * 1e-6])
        step, *_ = np.linalg.lstsq(jacobian, -r, rcond=None)
        x += step
        if np.abs(step).max() < 1e-6:
            return Pose(float(x[0]), float(x[1]), wrap(float(x[2])))
    return None


def rehearsal(setup, pose, sightings, chest=None, axis=None):
    """Lines comparing what the camera sees, standing at `pose`, with the setup file."""
    cam = setup.camera
    half = math.radians(cam.fov) / 2
    lines = []
    seen = {s.marker: s for s in sightings}
    for n, (mx, my) in sorted(setup.markers.items()):
        distance = math.dist((pose.x, pose.y), (mx, my))
        bearing = wrap(math.atan2(my - pose.y, mx - pose.x) - pose.heading)
        across = math.degrees(wrap(bearing - math.radians(cam.pan)))
        expected = f"{distance:.2f} m, {abs(across):.0f} degrees {'left' if across > 0 else 'right'}"
        if n in seen:
            s = seen[n]
            off = math.degrees(wrap(s.bearing - bearing))
            # Where this sighting puts the marker, if the camera stands where the file says.
            wx, wy = place(pose, s)
            moved = math.dist((wx, wy), (mx, my))
            where = f"; it appears to be at ({wx:.2f}, {wy:.2f}), the file says ({mx:.2f}, {my:.2f})"
            lines.append(
                f"marker {n}: {s.distance:.2f} m, expected {expected}; "
                f"{round(100 * (s.distance - distance) / distance):+d}% and {round(off):+d} degrees off"
                + (where if moved > MARKER_OFF else "")
            )
        elif abs(across) < math.degrees(half):
            hidden = clearance([(pose.x, pose.y), (mx, my)], setup.obstacles) <= 0
            far = distance >= marker_reach(setup, n, pose.x, pose.y)
            why = (
                "hidden behind furniture in the setup file"
                if hidden
                else f"too far, or turned too far away, to be read from here ({expected})"
                if far
                else f"expected at {expected}"
            )
            lines.append(f"marker {n}: not seen, {why}")
    for n in sorted(set(seen) - set(setup.markers)):
        lines.append(f"marker {n}: seen, but not in the setup file")
    fix = fix_from_markers(setup, pose, sightings)
    if fix is None:
        lines.append("position: two markers are needed to place the camera")
    else:
        off = math.dist((fix.x, fix.y), (pose.x, pose.y))
        turn = math.degrees(wrap(fix.heading - pose.heading))
        verdict = (
            "" if off <= GOOD else "; check where the camera stands, and the markers' places in the file"
        )
        lines.append(
            f"position: the markers put the camera {off:.2f} m and {round(turn):+d} degrees from "
            f"where the file says it stands{verdict}"
        )
    if setup.lens_height is None:
        lines.append("person: give the camera height in the setup file to check where they are")
    elif chest is None:
        lines.append("person: not seen")
    else:
        found = ground(cam, chest, setup.lens_height - CHEST_HEIGHT)
        if found is None:
            lines.append("person: seen, but too far up the picture to place")
        else:
            x, y = place(pose, found)
            off = math.dist((x, y), setup.person)
            verdict = "" if off <= MOVED else f"; more than {MOVED} m, so the rover would stop"
            lines.append(
                f"person: chest {found.distance:.2f} m away, {off:.2f} m from where the file says{verdict}"
            )
            if setup.head is not None and axis is not None:
                ends = [ground(cam, p, setup.lens_height - CHEST_HEIGHT) for p in axis]
                if None not in ends:
                    (sx, sy), (hx, hy) = (place(pose, e) for e in ends)
                    lies = math.atan2(sy - hy, sx - hx)
                    turn = math.degrees(wrap(lies - setup.head))
                    lines.append(f"lying: {round(turn):+d} degrees from the file")
    return lines


def rehearse(setup, views, camera, finder, clock=time.monotonic, show=None):
    """Watch through the camera, standing where the rover would, at each of `views` in
    turn (0 is the start). Nothing moves. `show(frame)` may answer "next" or "quit".
    Ends with what was last seen at each."""
    views = [views] if isinstance(views, int) else list(views)
    last = {}
    try:
        for i, view in enumerate(views):
            more = "N goes to the next place, " if i + 1 < len(views) else ""
            answer = _rehearse_one(setup, view, camera, finder, clock, show, more, last)
            if answer != "next":
                break
    finally:
        if len(last) > 1:
            print("Summary, as last seen:")
            for view, lines in last.items():
                where = "start" if view == 0 else f"view {view}"
                print(f"  {where}: " + ("; ".join(lines) or "nothing to compare"))


def _rehearse_one(setup, view, camera, finder, clock, show, more, last):
    import cv2

    pose, steady, frames, printed = view_pose(setup, view), Steadiness(), deque(maxlen=31), None
    found = deque()  # (time, chest, axis) over the last second, where a body was found
    where = "the start" if view == 0 else f"view {view}"
    print(
        f"Stand the camera at {where}: ({pose.x:.2f}, {pose.y:.2f}) m, facing so the person is in the middle."
    )
    print(f"Nothing moves. {more}Q quits.\n", flush=True)
    while True:
        ok, frame = camera.read()
        problem = "The camera stopped." if not ok else wrong_size(frame, setup.camera)
        if problem:
            print(problem)
            return "quit"
        t = clock()
        frames.append(t)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        still = steady.update(t, gray)
        small = cv2.resize(
            frame, (640, round(640 * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA
        )
        if finder(small) is not None:
            found.append((t, *torso(finder.points * (frame.shape[1] / 640))))
        while found and found[0][0] < t - 1.0:
            found.popleft()
        if printed is None or t - printed >= 1.0:
            printed = t
            rate = (len(frames) - 1) / (frames[-1] - frames[0]) if frames[-1] > frames[0] else 0.0
            state = {True: "still", False: "moving", None: "too plain to tell if still"}[still]
            chest, axis = typical([(c, a) for _, c, a in found])
            lines = rehearsal(setup, pose, find_markers(gray, setup.camera), chest, axis)
            last[view] = lines
            print("\n".join([f"{rate:.0f} pictures/s, picture {state}", *lines]) + "\n", flush=True)
        answer = show(frame) if show else None
        if answer in ("next", "quit"):
            return answer
