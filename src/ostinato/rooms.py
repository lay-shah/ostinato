"""Made-up rooms, to drive the simulated rover round many of them:
`python -m ostinato.rover_demo --random 80`.

Each room has a person lying any way (or with no head direction), markers on the walls of
a 7 m room facing in, up to four pieces of furniture, the camera on either side, and
"views": "auto". The setup check refuses some; the rest are driven, and any that come
within 1 m of the person, touch furniture, stop for the person, or fail to reach every
view are listed. Simulated, so kinder than a real room.
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np

from .rover import KEEP_OUT, State, clearance
from .setup_file import Setup, check_setup


def random_room(rng):
    """One made-up room, as the contents of a setup file."""
    walls = {}
    for n in range(1, int(rng.integers(4, 9))):
        a = rng.uniform(-math.pi, math.pi)
        walls[str(n)] = [
            round(3.5 * math.cos(a), 2),
            round(3.5 * math.sin(a), 2),
            round((math.degrees(a) + 180) % 360, 1),
        ]
    obstacles = []
    for _ in range(int(rng.integers(0, 5))):
        a, r = rng.uniform(-math.pi, math.pi), rng.uniform(2.0, 3.2)
        obstacles.append(
            [round(r * math.cos(a), 2), round(r * math.sin(a), 2), round(float(rng.uniform(0.15, 0.4)), 2)]
        )
    a = rng.uniform(-math.pi, math.pi)
    start = [round(2.7 * math.cos(a), 2), round(2.7 * math.sin(a), 2), round(math.degrees(a) + 180, 1)]
    head = round(float(rng.uniform(0, 360)), 1)
    person = [0, 0, head] if rng.random() < 0.8 else [0, 0]
    camera = {"fov": 70, "pitch": 20, "height": 0.8, "pan": float(rng.choice([90, -90]))}
    return {"track": 0.27, "ticks_per_meter": 2000, "start": start, "person": person, "views": "auto",
            "markers": walls, "obstacles": obstacles, "camera": camera, "battery_low": 10.5}  # fmt: skip


def survey(count, seed=7, say=print):
    """Drive `count` made-up rooms. Returns {"refused", "ok", "stopped", "unsafe"} counts."""
    from .rover_demo import RoverDemo

    rng, tally = np.random.default_rng(seed), {"refused": 0, "ok": 0, "stopped": 0, "unsafe": 0}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "room.json"
        for i in range(count):
            path.write_text(json.dumps(random_room(rng)))
            try:
                setup = Setup.load(path)
            except ValueError:
                tally["refused"] += 1
                continue
            if check_setup(setup)[0]:
                tally["refused"] += 1
                continue
            demo, nearest, furniture = RoverDemo(seed=i, setup=setup, quick=True), math.inf, math.inf
            while not demo.done and demo.t < 600:
                demo.step()
                p = demo.base.pose
                nearest = min(nearest, setup.body.distance(p.x, p.y))
                furniture = min(furniture, clearance([(p.x, p.y)] * 2, setup.obstacles))
            visited = {view for _, state, view in demo.mission.log if state == State.MEASURING.value}
            if nearest < KEEP_OUT or furniture < 0.15 or demo.robot.person_problem:
                tally["unsafe"] += 1
                say(f"room {i}: UNSAFE, {nearest:.2f} m from the person, {furniture:.2f} m from furniture")
            elif len(visited) < len(setup.views):
                tally["stopped"] += 1
                say(f"room {i}: stopped, {demo.robot.status()}")
            else:
                tally["ok"] += 1
    say(
        f"{count} rooms: {tally['refused']} refused by the check, {tally['ok']} measured at every view, "
        f"{tally['stopped']} stopped short, {tally['unsafe']} unsafe."
    )
    return tally
