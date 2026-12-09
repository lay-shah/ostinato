"""Watch the simulated rover find a view and measure: `python -m ostinato.rover_demo`,
or in your own room: `--setup room.json`.

The map, the wheels, the motor board, the markers' sightings, and the person are
drawn. The robot program, position tracking, drive limits, chest tracking, breathing
estimate, and decisions are the real code. Nothing here is a robot.
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .app import Monitor
from .breathing import Reading
from .chest import ChestTracker
from .decision import Action
from .demo import Demo
from .localize import Sighting
from .motors import seal
from .rehearse import torso
from .robot import Robot, Setup
from .room_map import bounds
from .rover import CHEST_HEIGHT, KEEP_OUT, RING, STOP, TRAVEL, Drive, Pose, SimulatedBase, State, wrap
from .setup_file import visible_markers
from .shake import Steadiness
from .ui import AMBER, BG, BLUE, CARD, DIM, GREEN, INK, LINE, font

W, H = 1080, 600
CAMERA = (24, 100, 544, 490)
MAP = (564, 100, 1056, 592)
DT = 1 / 15
BEARINGS = [0.5, 2.6, -2.7]  # beside the person, not at the head or feet
MARKERS = {1: (0.0, 3.0), 2: (2.6, 0.0), 3: (0.0, -3.3), 4: (-2.6, 0.0)}  # clear of the way round
TRACK = 0.27
TICKS = 2000  # per meter
SONAR_RANGE = 4.0  # m, about as far as a cheap ultrasonic sensor reads
ASK_SECONDS = 10.0
SHOULDERS, HIPS = 0.12, 0.38  # m from the middle of the chest toward the head, and the feet
WOBBLE = (8.0, 3.0, 0.5)  # px across the drawn picture, Hz, and seconds to die down, after stopping
LABEL = "SIMULATED: drawn person, map, and driving. No robot exists yet."


class Wheels:
    """A drawn motor board and wheels, on the port the robot program talks to.
    It obeys only checked commands, and stops when they stop coming."""

    def __init__(self, base, rng):
        self.base, self.rng = base, rng
        self.speeds, self.ticks, self.armed, self.heard = (0, 0), [0.0, 0.0], False, -1.0
        self.t, self._out = 0.0, b""

    def write(self, data):
        body = data.rstrip(b"\n")
        if seal(body[:-5].decode())[:-1] != body:
            return
        _, _, left, right = body[:-5].decode().split(",")
        left, right = int(left), int(right)
        if self.armed or (left == right == 0):
            self.armed, self.speeds, self.heard = True, (left, right), self.t

    def read(self):
        data, self._out = self._out, b""
        return data

    def run(self, t, dt):
        self.t = t
        if t - self.heard > 0.5:
            self.armed, self.speeds = False, (0, 0)
        left, right = (v / 1000 * (1 + self.rng.normal(0, 0.03)) for v in self.speeds)
        self.ticks = [a + b * dt * TICKS for a, b in zip(self.ticks, (left, right))]
        self.base.step(Drive((left + right) / 2, (right - left) / TRACK), dt)
        ms = round(t * 1000)
        # The distance sensors see the room's furniture, out to their range.
        front, rear = (round(1000 * max(0.02, min(SONAR_RANGE, d))) for d in self.base.ranges())
        self._out += seal(
            f"T,{ms},{int(self.ticks[0])},{int(self.ticks[1])},{front},{rear},{int(self.armed)}"
        )
        return self.speeds != (0, 0)


class RoverDemo:
    """One run. Call `step` once per frame."""

    def __init__(self, seed=1, setup=None, quick=False):
        """`setup`, from a setup file, drives that room instead of the drawn one. `quick`
        draws no pictures: the mast does not shake, and the chest is never seen, so it
        visits every view. For driving many rooms fast."""
        self.quick = quick
        rng = np.random.default_rng(seed)
        self.scene = Demo(lying=True)
        self.monitor = Monitor(ChestTracker(self.scene))
        if setup is None:
            setup = Setup(
                TRACK,
                TICKS,
                Pose(2.63, -0.57, 2.45),
                (0.0, 0.0),
                list(BEARINGS),
                dict(MARKERS),
                head=math.pi / 2,
            )
        self.setup = setup
        # Where it really is: a few centimeters from where the person placed it.
        s = setup.start
        really = Pose(s.x - 0.03, s.y - 0.03, s.heading - 0.05)
        self.base = SimulatedBase(really, setup.body, rng, obstacles=setup.obstacles, slip=0.0)
        self.wheels, self.rng = Wheels(self.base, rng), rng
        self.robot = Robot(setup, self.wheels, ask=True)
        left, bottom, right, top = bounds(setup)
        self.scale = min((MAP[2] - MAP[0] - 20) / (right - left), (MAP[3] - MAP[1] - 40) / (top - bottom))
        self.middle = ((left + right) / 2, (bottom + top) / 2)
        self.asked_at = None  # the drawn person never raises a hand
        self.mission = self.robot.mission
        self.t, self.drive, self.trail, self.seen = 0.0, STOP, [], []
        self.frame = self.reading = None
        self.steady, self.stopped_at, self.shaking = None, None, False

    def _pixel(self, x, y):
        """Where a point at chest height appears in the picture, or None if out of it."""
        cam, p = self.setup.camera, self.base.pose
        look = p.heading + math.radians(cam.pan)
        dx, dy = x - p.x, y - p.y
        ahead = dx * math.cos(look) + dy * math.sin(look)
        right = dx * math.sin(look) - dy * math.cos(look)
        if ahead <= 0.3:
            return None
        tilt, below = math.radians(cam.pitch), self.setup.lens_height - CHEST_HEIGHT
        point = np.array(
            [
                [
                    right,
                    below * math.cos(tilt) - ahead * math.sin(tilt),
                    below * math.sin(tilt) + ahead * math.cos(tilt),
                ]
            ]
        )
        pixel, _ = cv2.projectPoints(point, np.zeros(3), np.zeros(3), cam.matrix, cam.coefficients)
        u, v = pixel.ravel()
        return (float(u), float(v)) if 0 <= u < cam.width and 0 <= v < cam.height else None

    def sightings(self):
        """Markers in front of the camera, measured a little wrongly."""
        p, found = self.base.pose, []
        facing = p.heading + math.radians(self.setup.camera.pan)
        for number in visible_markers(self.setup, p.x, p.y, facing):
            x, y = self.setup.markers[number]
            bearing = wrap(math.atan2(y - p.y, x - p.x) - p.heading)
            distance = math.dist((x, y), (p.x, p.y)) * (1 + self.rng.normal(0, 0.02))
            found.append(Sighting(number, distance, bearing + self.rng.normal(0, 0.01)))
        return found

    def step(self):
        self.t += DT
        self.wheels.run(self.t, DT)
        measuring = self.mission.state is State.MEASURING
        self.reading, self.shaking = None, False
        if self.quick:
            self.frame = None
            if measuring:
                self.reading = Reading(None, 0.0, "chest not visible")
        elif self.mission.state is State.SETTLING:
            # The mast swings after the stop. The real steadiness check watches the picture.
            if self.steady is None:
                self.steady, self.stopped_at = Steadiness(), self.t
            self.scene.view = 1 if self.mission.view == 0 else 2
            size, hertz, decay = WOBBLE
            s = self.t - self.stopped_at
            dx = size * math.exp(-s / decay) * math.cos(2 * math.pi * hertz * s)
            frame = self.scene.draw(self.t)
            m = np.float32([[1, 0, dx], [0, 1, 0.3 * dx]])
            self.frame = cv2.warpAffine(frame, m, frame.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
            self.shaking = self.steady.update(self.t, cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)) is False
        elif measuring:
            # Debris hides the chest from the first viewpoint only.
            self.scene.view = 1 if self.mission.view == 0 else 2
            self.frame = self.scene.draw(self.t)
            self.reading = self.monitor.update(self.frame, self.t)
        else:
            self.frame = None
        if self.mission.state is not State.SETTLING:
            self.steady = None
        self.seen = self.sightings() if round(self.t / DT) % 5 == 0 else []
        chest = axis = None
        if measuring and self.setup.lens_height is not None:
            # Where the drawn person's shoulders and hips fall in the picture, as a pose model
            # gives them, for the checks that they are where, and lie the way, the setup file
            # says. The chest is found from them as on the rover.
            head = self.setup.head if self.setup.head is not None else 0.0
            cx, cy = self.setup.person
            along, across = (math.cos(head), math.sin(head)), (-math.sin(head), math.cos(head))
            points = [
                self._pixel(cx + k * along[0] + w * across[0], cy + k * along[1] + w * across[1])
                for k in (SHOULDERS, -HIPS)
                for w in (0.2, -0.2)
            ]
            if None in points:
                chest = self._pixel(cx, cy)  # part of the body out of the picture
            else:
                chest, axis = torso(points)
                axis = axis if self.setup.head is not None else None
        self.drive = self.robot.step(
            self.t,
            sightings=self.seen,
            reading=self.reading,
            asking=self.asking,
            shaking=self.shaking,
            chest=chest,
            axis=axis,
        )
        if self.mission.state is not State.MEASURING and measuring:
            self.monitor.reset()  # readings from one view never carry over
            self.asked_at = None
        elif self.robot.wants_ask:
            self.asked_at = self.t
        self.trail.append((self.base.pose.x, self.base.pose.y))

    @property
    def done(self):
        return self.mission.state is State.DONE

    @property
    def asking(self):
        """Asking lasts 10 s, as in the app. Silent here."""
        return self.asked_at is not None and self.t - self.asked_at < ASK_SECONDS

    def status(self):
        """Return (headline, detail, color)."""
        view = f"View {self.mission.view + 1} of {len(self.setup.views)}"
        if self.done:
            return (
                f"{self.mission.outcome.capitalize()} (simulated)",
                "The rover stays where it stopped.",
                GREEN if self.measured else AMBER,
            )
        if self.mission.state is State.MEASURING and self.asking:
            return (
                f"{view}: asking the person to raise a hand",
                "Spoken on the rover; silent here. No hand proves nothing.",
                AMBER,
            )
        if self.mission.state is State.MEASURING:
            r = self.reading
            now = (
                f"{r.bpm:.0f} breaths/min"
                if r and r.bpm is not None
                else f"unable to assess: {r.reason}"
                if r
                else "starting"
            )
            return f"{view}: stopped and measuring", now.capitalize(), BLUE
        if self.mission.state is State.DRIVING:
            why = "Moving to a better view" if self.mission.view else "Driving to the first view"
            if self.drive.speed < 0:
                return (
                    f"{view}: backwards at {-self.drive.speed:.1f} m/s",
                    "Going round this way backwards keeps the camera on the person and the markers.",
                    INK,
                )
            return (
                f"{view}: driving at {abs(self.drive.speed):.1f} m/s",
                f"{why}. Not measuring while moving.",
                INK,
            )
        if self.mission.state is State.SETTLING and self.shaking:
            return f"{view}: stopped, camera still shaking", "Measuring once the picture is still.", AMBER
        return f"{view}: {self.mission.state.value}", "Waiting until it is still before measuring.", INK

    def position(self):
        place = self.robot.localizer.uncertainty[0]
        if self.robot.localizer.lost:
            return "Position lost: a person must place it again"
        text = f"Position known within about {200 * place:.0f} cm"
        if not self.robot.localizer.good:
            text += ": turning to find a marker"
        return text

    @property
    def measured(self):
        a = self.mission.assessor
        return a is not None and a.decision.action is Action.REPORT

    def render(self):
        """The screen, in BGR."""
        image = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(image)
        headline, detail, color = self.status()
        d.rounded_rectangle((24, 14, W - 24, 86), 12, fill=CARD, outline=color, width=2)
        d.text((44, 20), headline, font=font(26), fill=color)
        d.text((44, 56), detail, font=font(16), fill=INK)
        self._map(d)
        x0, y0, x1, y1 = CAMERA
        d.rounded_rectangle(CAMERA, 12, fill=CARD, outline=LINE)
        if self.frame is None:
            text = "Camera off while driving" if not self.done else "Finished. Press R to run again."
            d.text(((x0 + x1) / 2, (y0 + y1) / 2), text, font=font(20), fill=DIM, anchor="mm")
        d.text((24, 506), f"{self.t:.0f} s     {self.position()}", font=font(18), fill=INK)
        d.text((24, 536), LABEL, font=font(15), fill=AMBER)
        d.text((24, 562), "R  Run again     Q  Quit", font=font(15), fill=DIM)
        screen = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        if self.frame is not None:
            view = self.frame.copy()
            if self.monitor.tracker.box:
                a, b, c, e, _ = self.monitor.tracker.box
                cv2.rectangle(view, (a, b), (c, e), GREEN[::-1], 2)
            screen[y0:y1, x0:x1] = cv2.resize(view, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        return screen

    def _at(self, x, y):
        mx, my = self.middle
        return (MAP[0] + MAP[2]) / 2 + (x - mx) * self.scale, (MAP[1] + MAP[3]) / 2 - 15 - (
            y - my
        ) * self.scale

    def _around(self, d, clearance, **style):
        """The line `clearance` from the person's body: round a point, longer round a body."""
        body = self.robot.setup.body
        points = [self._at(*body.around(a, clearance)) for a in np.linspace(-math.pi, math.pi, 73)]
        d.line(points, joint="curve", **style)

    def _map(self, d):
        d.rounded_rectangle(MAP, 12, fill=CARD, outline=LINE)
        self._around(d, KEEP_OUT, fill=AMBER, width=2)
        self._around(d, TRAVEL, fill=LINE, width=1)  # the way round; views come in to RING
        for ox, oy, radius in self.setup.obstacles:
            (x0, y0), (x1, y1) = self._at(ox - radius, oy + radius), self._at(ox + radius, oy - radius)
            d.ellipse((x0, y0, x1, y1), fill=(120, 132, 144))
        # Drawn to the size the rover allows for: HEAD from the chest one way, FEET the other.
        head, feet = self.setup.body.ends
        d.line([self._at(*head), self._at(*feet)], fill=(84, 138, 190), width=max(4, round(0.4 * self.scale)))
        hx, hy = self._at(*head)
        r = 0.12 * self.scale
        d.ellipse((hx - r, hy - r, hx + r, hy + r), fill=(186, 140, 104))
        d.text(
            ((MAP[0] + MAP[2]) / 2, MAP[3] - 10),
            "From above. Orange: 1 m keep-out, and where it thinks it is",
            font=font(14),
            fill=DIM,
            anchor="md",
        )
        for i, bearing in enumerate(self.setup.views):
            vx, vy = self._at(*self.robot.setup.body.around(bearing, RING))
            fill = BLUE if i == self.mission.view else DIM
            d.ellipse((vx - 11, vy - 11, vx + 11, vy + 11), outline=fill, width=2)
            d.text((vx, vy), str(i + 1), font=font(13), fill=fill, anchor="mm")
        seen = {s.marker for s in self.seen}
        for number, (mx, my) in self.setup.markers.items():
            x, y = self._at(mx, my)
            d.rectangle((x - 9, y - 9, x + 9, y + 9), fill=BLUE if number in seen else INK)
            d.text((x, y), str(number), font=font(12), fill=CARD, anchor="mm")
        if len(self.trail) > 1:
            d.line([self._at(*p) for p in self.trail], fill=DIM, width=2)
        e, spread = self.robot.localizer.pose, 2 * self.robot.localizer.uncertainty[0]
        ex, ey = self._at(e.x, e.y)
        r = max(4.0, spread * self.scale)
        d.ellipse((ex - r, ey - r, ex + r, ey + r), outline=AMBER, width=2)
        p = self.base.pose
        c, s = math.cos(p.heading), math.sin(p.heading)
        corners = [(0.18, 0.0), (-0.14, 0.12), (-0.14, -0.12)]
        d.polygon([self._at(p.x + a * c - b * s, p.y + a * s + b * c) for a, b in corners], fill=GREEN)
        if self.frame is not None:  # where the camera looks
            for spread in (-0.45, 0.45):
                a = p.heading + math.radians(self.setup.camera.pan) + spread
                d.line([self._at(p.x, p.y), self._at(p.x + math.cos(a), p.y + math.sin(a))], fill=BLUE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, help="drive this room's setup file instead of the drawn room")
    parser.add_argument(
        "--log", type=Path, help="with --setup: save the run like the rover's own, for --replay (a new file)"
    )
    parser.add_argument("--no-window", action="store_true", help="run to the end at once, without drawing")
    parser.add_argument("--random", type=int, metavar="N", help="drive N made-up rooms at once, and count")
    args = parser.parse_args(argv)
    if args.random:
        from .rooms import survey

        survey(args.random)
        return
    if args.log and not args.setup:
        parser.error("--log needs --setup, so that the run can be replayed against it")
    setup = log = None
    try:
        if args.setup:
            setup = Setup.load(args.setup)
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            log = args.log.open("x")
            log.write(json.dumps({"setup": json.loads(args.setup.read_text()), "simulated": True}) + "\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if args.no_window:
        demo, logged = RoverDemo(setup=setup), -1.0
        while not demo.done and demo.t < 600:
            demo.step()
            if log and demo.t - logged >= 0.5:
                log.write(json.dumps(demo.robot.record(demo.t)) + "\n")
                logged = demo.t
        if log:
            log.write(json.dumps(demo.robot.record(demo.t)) + "\n")  # how it ended, always
            log.close()
        print(f"{demo.t:.0f} s, simulated: {demo.mission.outcome}")
        return
    title = "Ostinato rover simulation"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(title, W, H)
    demo, due = RoverDemo(setup=setup), time.monotonic()
    try:
        while True:
            if not demo.done:
                demo.step()
            cv2.imshow(title, demo.render())
            due = max(due + DT, time.monotonic())
            key = cv2.waitKey(max(1, int((due - time.monotonic()) * 1000))) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                demo = RoverDemo(setup=setup)
            if time.monotonic() < due:
                time.sleep(max(0.0, due - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
