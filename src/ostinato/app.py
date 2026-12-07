"""Live breathing monitor: `ostinato`. Video is never saved."""

import argparse
import time
from collections import deque

import cv2
import numpy as np

from .breathing import Reading, estimate
from .chest import ChestTracker, PoseFinder
from .decision import Action, Assessor
from .demo import LABEL, Demo
from .report import Recorder, save
from .response import ResponseCheck, Speaker
from .ui import H, W, compose

TITLE = "Ostinato"
WINDOW = 30.0  # seconds of signal used for each reading
EXTRA_VIEWS = 2  # times the app may ask for a different camera position


CAMERA_TRIES = 20  # about one second apart, while macOS asks for permission


def open_camera(index, sleep=time.sleep):
    """Open a camera, waiting for a permission prompt to be answered."""
    for n in range(CAMERA_TRIES):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            return cap
        cap.release()
        if n == 0:
            print("Waiting for the camera. If asked, allow camera access. Press Ctrl+C to stop.", flush=True)
        sleep(1)
    return None


class Monitor:
    """Rolling window of chest motion."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.samples = deque()
        self.background = deque()
        self.head = deque()
        self.sideways = deque()
        self.sides = deque()
        self.light = deque()
        self.reading = Reading(None, 0.0, "need more data")
        self.tracking = "starting"
        self._last_estimate = -np.inf

    def reset(self, reason="need more data"):
        self.tracker.reset()
        self._forget(reason)

    def _forget(self, reason):
        self.samples.clear()
        self.background.clear()
        self.head.clear()
        self.sideways.clear()
        self.sides.clear()
        self.light.clear()
        self.reading = Reading(None, 0.0, reason)
        self._last_estimate = -np.inf

    def update(self, frame, t):
        if self.samples and t - self.samples[-1][0] > 1.0:
            self.reset("stream interrupted")  # old and new do not join up
        value, self.tracking = self.tracker.update(frame)
        if getattr(self.tracker, "switched", False):
            # Readings of one person must never be shown for another.
            self._forget("need more data")
        self.samples.append((t, value))
        self.background.append(self.tracker.background)
        self.head.append(self.tracker.head)
        self.sideways.append(self.tracker.sideways)
        self.sides.append(tuple(self.tracker.sides))
        self.light.append(getattr(self.tracker, "light", np.nan))
        while t - self.samples[0][0] > WINDOW:
            self.samples.popleft()
            self.background.popleft()
            self.head.popleft()
            self.sideways.popleft()
            self.sides.popleft()
            self.light.popleft()
        # Never keep showing an old rate once tracking is lost.
        if not np.isfinite(value):
            self.reading = Reading(None, 0.0, self.tracking)
        elif t - self._last_estimate >= 1.0 or self.reading.reason == self.tracking:
            self._last_estimate = t
            self.reading = estimate(
                *zip(*self.samples), self.background, self.head, self.sideways, self.sides, light=self.light
            )
        return self.reading


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-prompt", action="store_true", help="do not ask for a response on its own")
    parser.add_argument("--video", help="analyze a local video instead of the camera")
    parser.add_argument("--demo", action="store_true", help="show a synthetic scene, without a camera")
    parser.add_argument("--demo-lying", action="store_true", help="as --demo, with the person lying down")
    parser.add_argument("--reports", default="data", help="folder for reports saved with S (default: data)")
    args = parser.parse_args(argv)
    if args.demo + args.demo_lying + bool(args.video) > 1:
        parser.error("choose one of --demo, --demo-lying, and --video")
    demo = Demo(lying=args.demo_lying) if args.demo or args.demo_lying else None

    try:
        cap = demo or (cv2.VideoCapture(args.video) if args.video else open_camera(args.camera))
    except KeyboardInterrupt:
        parser.exit(1, "Stopped.\n")
    if cap is None or not cap.isOpened():
        parser.exit(
            1,
            "Could not open the camera or video. On a Mac, allow your terminal app in System Settings,\n"
            "Privacy & Security, Camera, then quit and reopen it. Another app may also be using the camera.\n",
        )
    fps = cap.get(cv2.CAP_PROP_FPS)
    if args.video and not fps > 0:
        parser.exit(1, "The video has no usable frame rate.\n")
    finder = demo or PoseFinder()
    monitor = Monitor(ChestTracker(finder))
    prompts = not (args.video or args.no_prompt)
    assessor = Assessor(0.0, EXTRA_VIEWS, ask_first=prompts)
    check = ResponseCheck(Speaker())
    recorder = Recorder(LABEL if demo else None)
    note, note_until = None, 0.0
    start, n = time.monotonic(), 0
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(TITLE, W, H)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] > 640:
                scale = 640 / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            t = n / fps if args.video else time.monotonic() - start
            n += 1
            reading = monitor.update(frame, t)
            responded = check.update(t, finder.body)
            decision = assessor.update(t, reading, responded, check.active)
            if decision.final:
                if check.active:
                    check.cancel()
            elif assessor.wants_ask:
                check.ask(t)
            view = EXTRA_VIEWS + 1 - assessor.views_left - (decision.action is Action.MOVE)
            screen, _ = compose(frame, monitor, decision, check, view, EXTRA_VIEWS + 1, WINDOW, LABEL if demo else None, note if t < note_until else None)
            recorder.update(t, reading, decision, check, view)
            cv2.imshow(TITLE, screen)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("v") and not (decision.final or args.video):
                check.ask(t)
            elif key == ord("s"):
                try:
                    path = save(recorder, args.reports)
                    note = f"Saved {path.name}"
                    print(f"Saved {path}", flush=True)
                except (OSError, ValueError) as error:
                    note = f"Could not save: {error}"
                    print(note, flush=True)
                note_until = t + 5
            elif (key == ord("m") and decision.action is Action.MOVE) or (demo and demo.step(t, decision)):
                monitor.reset()
                check.cancel()
                assessor.arrived(t)
            elif key == ord("r"):
                monitor.reset()
                check.cancel()
                assessor = Assessor(t, EXTRA_VIEWS, ask_first=prompts)
                recorder.restart(t)
                if demo:
                    demo.restart()
    except KeyboardInterrupt:
        pass
    finally:
        check.cancel()
        cap.release()
        finder.close()
        cv2.destroyAllWindows()
    r = monitor.reading
    d = assessor.decision
    print(f"Decision: {d.action.value}, {d.status.value} ({d.reason})")
    print(
        f"Last reading: {r.status}"
        + (f", {r.bpm:.1f} breaths/min" if r.bpm is not None else f" ({r.reason})")
    )


if __name__ == "__main__":
    main()
