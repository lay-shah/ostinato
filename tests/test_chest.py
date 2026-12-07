import cv2
import numpy as np
import pytest

from ostinato.app import Monitor
from ostinato.breathing import Reading
from ostinato.chest import ChestTracker
from ostinato.decision import Assessor

POINTS = np.array([[420, 160], [220, 160], [390, 420], [250, 420]], float)


def texture(seed, h, w):
    img = np.random.default_rng(seed).integers(0, 255, (h, w), np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.cvtColor(cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)


BACK, BODY = texture(0, 480, 640), texture(1, 480, 640)
MASK = np.zeros((480, 640), np.uint8)
MASK[130:470, 190:450] = 1


def shift(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (640, 480), borderMode=cv2.BORDER_REFLECT)


def scene(dy, cam=(0, 0)):
    frame = np.where(MASK[..., None] == 1, shift(BODY, 0, dy), BACK)
    return shift(frame, *cam) if any(cam) else frame


def run(bpm, shake=0.0, amp=2.0, seconds=28, fps=15, visible=lambda t: True):
    now = [0.0]
    monitor = Monitor(ChestTracker(lambda f: POINTS if visible(now[0]) else None))
    for i in range(seconds * fps):
        t = now[0] = i / fps
        cam = (0, shake * np.sin(2 * np.pi * 0.4 * t))
        monitor.update(scene(amp * np.sin(2 * np.pi * bpm / 60 * t), cam), t)
    return monitor


def test_measures_moving_chest():
    assert run(15).reading.bpm == pytest.approx(15, abs=1)


def test_compensates_for_small_camera_motion():
    assert run(15, shake=1.5).reading.bpm == pytest.approx(15, abs=1)


def test_still_chest_is_not_given_a_rate():
    assert run(15, amp=0).reading.bpm is None


def test_camera_motion_alone_is_not_given_a_rate():
    assert run(15, amp=0, shake=1.5).reading.bpm is None


def test_old_rate_is_dropped_when_view_is_blocked():
    m = run(15, visible=lambda t: t < 27.5)
    assert m.reading.bpm is None
    assert m.reading.reason == "chest not visible"


def test_stalled_stream_restarts():
    m = run(15)
    m.update(scene(0), 45.0)
    assert m.reading.bpm is None and len(m.samples) == 1


def test_reset_discards_signal_from_old_view():
    m = run(15)
    m.reset()
    assert m.reading.bpm is None and not m.samples and m.tracker.box is None


def test_paired_trial_from_synthetic_frames_to_decision(monkeypatch, tmp_path, capsys):
    """Exercise the public CLI with simulated video, pose landmarks, clock, and counts."""
    import json
    from types import SimpleNamespace

    from ostinato import chest, viewpoints

    clock = [0.0]
    captures = []

    class Camera:
        def __init__(self, index):
            self.frame = 0
            self.closed = False
            captures.append(self)

        def isOpened(self):
            return True

        def read(self):
            self.frame += 1
            clock[0] += 1 / 12
            phase = 2 * np.pi * 16 / 60 * self.frame / 12
            return True, scene(2 * np.sin(phase))

        def release(self):
            self.closed = True

    class Pose:
        def __call__(self, frame):
            return None if len(captures) == 1 else POINTS

        def close(self):
            pass

    answers = iter(["", "", "8", "", "", "8"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    monkeypatch.setattr(chest, "PoseFinder", Pose)
    monkeypatch.setattr(viewpoints, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    path = tmp_path / "synthetic.json"
    viewpoints.main(["trial", str(path), "--views", "occluded", "visible"])
    capsys.readouterr()
    assert all(camera.closed for camera in captures)
    viewpoints.main(["report", str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report["coverage"] == 0.5
    assert report["accurate_second_view_recoveries"] == 1
    viewpoints.main(["replay", str(path)])
    runs = json.loads(capsys.readouterr().out)["runs"]
    assert [event["action"] for event in runs[0]["events"]] == ["move", "report"]
    assert runs[0]["time_to_usable_s"] > runs[1]["time_to_usable_s"] > 0


def test_trial_replay_matches_live_rules_through_brief_dropouts(monkeypatch):
    """Tracking drops for part of every second, between would-be one-second samples."""
    from types import SimpleNamespace

    from ostinato import chest, viewpoints
    from ostinato.decision import Action, Limits

    fps = 12
    clock = [0.0]
    frames = []

    def blocked(t):
        return 0.4 < t % 1 < 0.8

    class Camera:
        def __init__(self, index):
            pass

        def isOpened(self):
            return True

        def read(self):
            clock[0] += 1 / fps
            frames.append((clock[0], scene(2 * np.sin(2 * np.pi * 16 / 60 * clock[0]))))
            return True, frames[-1][1]

        def release(self):
            pass

    class Pose:
        def __call__(self, frame):
            return None if blocked(clock[0]) else POINTS

        def close(self):
            pass

    answers = iter(["", "", "8"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    monkeypatch.setattr(chest, "PoseFinder", Pose)
    monkeypatch.setattr(viewpoints, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    # A clear estimate from 25 s isolates how dropouts affect confirmation.
    monkeypatch.setattr(
        "ostinato.app.estimate",
        lambda t, x, *_, **__: (
            Reading(16.0, 0.9, "ok") if t[-1] >= 25 else Reading(None, 0.0, "need more data")
        ),
    )
    row = viewpoints.capture(0, "A")
    reasons = [r[3] for r in row.trace]
    assert len(row.trace) > 25 * fps and reasons.count("chest not visible") > 60
    assert any(r[1] is not None for r in row.trace)

    now = [0.0]
    monitor = Monitor(ChestTracker(lambda f: None if blocked(now[0]) else POINTS))
    live = Assessor(0, 1, Limits(view_seconds=viewpoints.WINDOW_SECONDS))
    for t, frame in frames:
        now[0] = t
        if t < viewpoints.WINDOW_SECONDS:
            assert live.update(t, monitor.update(frame, t)).bpm is None
    other = viewpoints.Observation("B", 30, None, 0, "chest not visible", 8, row.trace)
    run_a = viewpoints.replay([row, other])["runs"][0]
    assert run_a["events"][0]["action"] == Action.MOVE.value
    assert run_a["time_to_usable_s"] is None


def test_finished_rate_is_marked_as_past():
    from ostinato.ui import decision_text

    a = Assessor(0, 1)
    a.update(25, Reading(16.0, 0.9, "ok"))
    headline, _ = decision_text(a.update(28, Reading(16.0, 0.9, "ok")))
    assert headline == "PAST RESULT at 28s: 16.0 breaths/min"


def test_chest_cut_off_by_a_close_webcam_is_still_measured():
    from ostinato.chest import chest_box

    # Positions the pose model gave for a real seated frame, 640 x 360.
    pts = np.array([[412, 252], [240, 240], [380, 498], [255, 493]], float)
    _, y0, _, y1, _ = chest_box(pts, (360, 640))
    assert y1 == 360 and y1 - y0 > 90
    assert chest_box(pts + [0, 60], (360, 640)) is None  # too little chest left
    assert chest_box(pts + [260, 0], (360, 640)) is None


@pytest.mark.parametrize("breathing_px", [0, 2])
def test_moving_curtain_is_never_mistaken_for_breathing(breathing_px):
    """A swaying background with a still chest once gave a confident rate."""
    monitor = Monitor(ChestTracker(lambda f: POINTS))
    for i in range(28 * 15):
        t = i / 15
        sway = shift(BACK, 0, 3 * np.sin(2 * np.pi * 18 / 60 * t))
        body = shift(BODY, 0, breathing_px * np.sin(2 * np.pi * 13 / 60 * t))
        monitor.update(np.where(MASK[..., None] == 1, body, sway), t)
    assert monitor.reading.bpm is None
    if not breathing_px:
        assert monitor.reading.reason == "background moving"


def test_background_is_kept_in_step_with_samples():
    m = run(15, seconds=33)
    assert len(m.background) == len(m.samples)
    m.reset()
    assert not m.background


HEAD = np.zeros((480, 640), np.uint8)
HEAD[10:130, 265:375] = 1
FACE = texture(5, 480, 640)


@pytest.mark.parametrize(("head_px", "measured"), [(0.0, True), (1.2, True), (2.4, False)])
def test_rocking_moves_the_head_as_much_as_the_chest(head_px, measured):
    monitor = Monitor(ChestTracker(lambda f: POINTS))
    for i in range(28 * 15):
        wave = np.sin(2 * np.pi * 16 / 60 * i / 15)
        frame = np.where(HEAD[..., None] == 1, shift(FACE, 0, head_px * wave), scene(2 * wave))
        monitor.update(frame, i / 15)
    if measured:
        assert monitor.reading.bpm == pytest.approx(16, abs=1)
    else:
        assert monitor.reading.bpm is None and monitor.reading.reason == "whole body moving"


def test_resolution_change_and_bad_landmarks_do_not_crash():
    sizes = [(480, 640), (480, 640), (333, 501), (333, 501), (720, 1280), (480, 640)]
    tracker = ChestTracker(lambda f: POINTS * [f.shape[1] / 640, f.shape[0] / 480])
    for h, w in sizes:
        tracker.update(np.full((h, w, 3), 90, np.uint8))
    for value in (np.nan, np.inf, -np.inf, 1e12):
        tracker = ChestTracker(lambda f, v=value: POINTS * v)
        assert tracker.update(scene(0))[1] == "chest not visible"


def lying(angle, skew=1.0):
    """Landmarks and body mask for a torso turned in the image. `skew` shortens the
    shoulder line, as when a lying person is seen from a low camera at the side."""
    a = np.radians(angle)
    down = np.array([-np.sin(a), np.cos(a)])  # shoulders to hips; 0 degrees is upright
    across = np.array([np.cos(a), np.sin(a)])
    middle = np.array([320, 240]) - 90 * down
    across = across * skew
    points = np.array(
        [
            middle + 65 * across,
            middle - 65 * across,
            middle + 190 * down + 45 * across,
            middle + 190 * down - 45 * across,
        ]
    )
    outline = [
        middle - 85 * across,
        middle + 85 * across,
        middle + 200 * down + 75 * across,
        middle + 200 * down - 75 * across,
    ]
    body, head = (np.zeros((480, 640), np.uint8) for _ in range(2))
    cv2.fillPoly(body, [np.int32(outline)], 1)
    cv2.circle(head, np.int32(middle - 70 * down).tolist(), 42, 1, -1)
    return points, body, head


def run_lying(points, body, head, bpm=15, amp=2.0, head_amp=0.0, sway=0.0, shake=0.0, noise=0.0, fps=10):
    rng = np.random.default_rng(1000)
    monitor = Monitor(ChestTracker(lambda f: points))
    for i in range(28 * fps):
        wave = np.sin(2 * np.pi * bpm / 60 * i / fps)
        frame = shift(BACK, 0, sway * wave)
        # Only the chest rises, not the hips and legs.
        frame = np.where(body[..., None] == 1, shift(BODY, 0, amp * wave), frame)
        frame = np.where(head[..., None] == 1, shift(FACE, 0, head_amp * wave), frame)
        if shake:
            frame = shift(frame, 0, shake * np.sin(2 * np.pi * 0.4 * i / fps))
        if noise:
            frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
        monitor.update(frame, i / fps)
    return monitor


@pytest.mark.parametrize(("angle", "skew"), [(90, 1.0), (90, 0.6), (135, 0.7), (180, 1.0), (-45, 1.0)])
def test_measures_a_person_lying_at_any_angle(angle, skew):
    monitor = run_lying(*lying(angle, skew), shake=1.0, noise=3.0)
    assert monitor.reading.bpm == pytest.approx(15, abs=1), monitor.reading.reason


@pytest.mark.parametrize("angle", [90, -60])
def test_lying_still_rocking_or_moving_background_gives_no_rate(angle):
    scene_parts = lying(angle)
    assert run_lying(*scene_parts, amp=0, noise=3.0).reading.bpm is None
    assert run_lying(*scene_parts, amp=0, shake=1.5).reading.bpm is None
    assert run_lying(*scene_parts, amp=0, sway=3.0).reading.bpm is None
    rocking = run_lying(*scene_parts, head_amp=2.2).reading
    assert rocking.bpm is None and rocking.reason == "whole body moving"


def test_chest_region_follows_the_body():
    from ostinato.chest import chest_box

    points, body, _ = lying(90)
    x0, y0, x1, y1, _ = chest_box(points, (480, 640))
    inside = body[y0:y1, x0:x1].mean()
    assert inside > 0.95
    assert chest_box(points + [-380, 0], (480, 640)) is None


@pytest.fixture(scope="module")
def pair():
    people = [(POINTS - [320, 240]) * 0.6 + at for at in ([170, 240], [480, 240])]
    masks = []
    for p in people:
        mask = np.zeros((480, 640), np.uint8)
        (x0, y0), (x1, y1) = np.int32(p.min(0) - 18), np.int32(p.max(0) + [18, 30])
        mask[y0:y1, x0:x1] = 1
        masks.append(mask[..., None])
    return people, masks


def watch_pair(pair, who, seconds, fps=10):
    """`who` gives the person the pose model finds at each time. Only the first breathes."""
    people, masks = pair
    now = [0.0]
    monitor, shown = Monitor(ChestTracker(lambda f: people[who(now[0])])), []
    for i in range(int(seconds * fps)):
        t = now[0] = i / fps
        frame = np.where(masks[0] == 1, shift(BODY, 0, 2 * np.sin(2 * np.pi * 15 / 60 * t)), BACK)
        monitor.update(np.where(masks[1] == 1, FACE, frame), t)
        if monitor.reading.bpm is not None:
            shown.append(t)
    return monitor, shown


def test_one_persons_rate_is_never_shown_for_another(pair):
    monitor, shown = watch_pair(pair, lambda t: int(t > 28), 30)
    assert shown and max(shown) <= 28
    assert monitor.reading.bpm is None and monitor.samples[0][0] > 28


def test_brief_pose_glitches_do_not_restart_the_window(pair):
    monitor, _ = watch_pair(pair, lambda t: int(round(t * 10) % 37 == 5), 28)
    assert monitor.reading.bpm == pytest.approx(15, abs=1)


def test_noise_on_a_plain_wall_or_shirt_is_not_followed():
    rng = np.random.default_rng(1001)
    plain = np.full_like(BACK, 150)
    for body, back, reason in (
        (BODY, plain, "cannot check camera motion"),
        (plain, BACK, "not enough chest detail"),
    ):
        monitor = Monitor(ChestTracker(lambda f: POINTS))
        for i in range(40):
            frame = np.where(MASK[..., None] == 1, body, back) + rng.normal(0, 4, BACK.shape)
            monitor.update(np.clip(frame, 0, 255).astype(np.uint8), i / 10)
            assert i == 0 or monitor.tracking == reason


def test_bobbing_camera_with_a_faint_wall_is_never_breathing():
    """Only part of the camera motion can be measured, and the rest once gave a rate."""
    rng = np.random.default_rng(1002)
    faint = np.clip(150 + (BACK.astype(float) - 128) * 0.06, 0, 255).astype(np.uint8)
    still = np.where(MASK[..., None] == 1, BODY, faint)
    still = np.where(HEAD[..., None] == 1, np.full_like(BACK, 120), still)  # no detail on the face
    monitor = Monitor(ChestTracker(lambda f: POINTS))
    for i in range(280):
        frame = shift(still, 0, 1.5 * np.sin(2 * np.pi * 20 / 60 * i / 10)) + rng.normal(0, 1, still.shape)
        monitor.update(np.clip(frame, 0, 255).astype(np.uint8), i / 10)
    assert monitor.reading.bpm is None


def sway(across, up, breath=0.0):
    """Upper body moving as one, with the head still."""
    monitor = Monitor(ChestTracker(lambda f: POINTS))
    for i in range(280):
        wave, slow = (np.sin(2 * np.pi * bpm / 60 * i / 10) for bpm in (16, 7))
        dx, dy = (across * slow, breath * wave) if breath else (across * wave, up * wave)
        frame = np.where(MASK[..., None] == 1, shift(BODY, dx, dy), BACK)
        monitor.update(np.where(HEAD[..., None] == 1, FACE, frame), i / 10)
    return monitor.reading


def test_swaying_sideways_is_never_breathing():
    reading = sway(across=3.0, up=0.5)
    assert reading.bpm is None and reading.reason == "whole body moving"


def test_breathing_is_measured_through_unrelated_sideways_motion():
    assert sway(across=2.0, up=0.0, breath=2.0).bpm == pytest.approx(16, abs=1)


def test_person_tilted_between_upright_and_lying_is_still_measured():
    from ostinato.response import LYING_TILT

    rng = np.random.default_rng(1003)
    points, body, head = lying(LYING_TILT, 0.55)
    monitor = Monitor(ChestTracker(lambda f: points + rng.normal(0, 1.0, points.shape)))
    for i in range(280):
        frame = np.where(body[..., None] == 1, shift(BODY, 0, 2 * np.sin(2 * np.pi * 15 / 60 * i / 10)), BACK)
        monitor.update(np.where(head[..., None] == 1, FACE, frame), i / 10)
    assert monitor.reading.bpm == pytest.approx(15, abs=1)


@pytest.mark.parametrize(("ripple", "measured"), [(True, False), (False, True)])
def test_wind_rippling_across_clothing_is_never_breathing(ripple, measured):
    y, x = np.mgrid[0:480, 0:640].astype(np.float32)
    still = np.where(MASK[..., None] == 1, BODY, BACK)
    monitor = Monitor(ChestTracker(lambda f: POINTS))
    for i in range(280):
        wave = 2 * np.pi * 16 / 60 * i / 10
        dy = MASK * 1.2 * np.sin(wave + (x / 40 if ripple else 0))
        monitor.update(cv2.remap(still, x, (y - dy).astype(np.float32), cv2.INTER_LINEAR), i / 10)
    assert (monitor.reading.bpm is not None) == measured
    assert len(monitor.sides) == len(monitor.samples)


def test_lying_chest_seen_from_too_low_is_not_used():
    from ostinato.chest import chest_box

    assert chest_box(lying(90, 0.6)[0], (480, 640)) is not None
    assert chest_box(lying(90, 0.15)[0], (480, 640)) is None


def test_chest_parts_split_both_ways():
    """The upper and lower chest moving oppositely is not one breathing motion."""
    monitor = Monitor(ChestTracker(lambda f: POINTS))
    lower = MASK.copy()
    lower[:235] = 0
    for i in range(280):
        wave = 2 * np.sin(2 * np.pi * 16 / 60 * i / 10)
        frame = np.where(MASK[..., None] == 1, shift(BODY, 0, wave), BACK)
        monitor.update(np.where(lower[..., None] == 1, shift(BODY, 0, -0.6 * wave), frame), i / 10)
    _, _, one_end, other_end = np.array(monitor.sides).T
    assert np.corrcoef(one_end, other_end)[0, 1] < 0
    assert monitor.reading.bpm is None


class _Mark:
    def __init__(self, x, y, visibility):
        self.x, self.y, self.visibility = x, y, visibility


def _pose_finder(monkeypatch, marks):
    """A PoseFinder whose pose model, standing in for mediapipe's, sees `marks`."""
    import sys
    import types

    from ostinato.chest import PoseFinder

    class Pose:
        closed = False

        def __init__(self, model_complexity):
            pass

        def process(self, rgb):
            landmarks = None if marks is None else types.SimpleNamespace(landmark=marks)
            return types.SimpleNamespace(pose_landmarks=landmarks)

        def close(self):
            Pose.closed = True

    mp = types.SimpleNamespace(solutions=types.SimpleNamespace(pose=types.SimpleNamespace(Pose=Pose)))
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    return PoseFinder(), Pose


def _marks(shoulders=0.9):
    marks = [_Mark(0.5, 0.5, 0.9) for _ in range(33)]
    marks[0] = _Mark(0.5, 0.15, 0.9)  # the nose, above the shoulders
    marks[11], marks[12] = _Mark(0.6, 0.3, shoulders), _Mark(0.4, 0.3, shoulders)
    marks[23], marks[24] = _Mark(0.58, 0.7, 0.9), _Mark(0.42, 0.7, 0.9)
    return marks


def test_pose_finder_gives_shoulders_and_hips_in_pixels(monkeypatch):
    finder, pose = _pose_finder(monkeypatch, _marks())
    points = finder(np.zeros((480, 640, 3), np.uint8))
    np.testing.assert_allclose(points, [[384, 144], [256, 144], [371.2, 336], [268.8, 336]])
    assert finder.points is points and finder.body is not None
    finder.close()
    assert pose.closed


def test_pose_finder_gives_nothing_with_the_shoulders_unclear(monkeypatch):
    finder, _ = _pose_finder(monkeypatch, _marks(shoulders=0.5))
    assert finder(np.zeros((480, 640, 3), np.uint8)) is None
    assert finder.points is None and finder.body is None


def test_pose_finder_gives_nothing_with_no_one_in_view(monkeypatch):
    finder, _ = _pose_finder(monkeypatch, None)
    assert finder(np.zeros((480, 640, 3), np.uint8)) is None
    assert finder.points is None and finder.body is None


def test_a_trial_that_switches_to_someone_else_ends_without_their_motion(monkeypatch):
    # Mid-trial the pose jumps to another person. The monitor lets go of the first
    # person's motion; the trial used to pass it all on anyway and crash.
    from types import SimpleNamespace

    from ostinato import chest, viewpoints

    clock, fps = [0.0], 12

    class Camera:
        def __init__(self, index):
            pass

        def isOpened(self):
            return True

        def read(self):
            clock[0] += 1 / fps
            return True, scene(2 * np.sin(2 * np.pi * 16 / 60 * clock[0]))

        def release(self):
            pass

    class Pose:
        def __call__(self, frame):
            return POINTS + ([150, 0] if clock[0] > 15 else 0)

        def close(self):
            pass

    answers = iter(["", "", "8"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    monkeypatch.setattr(chest, "PoseFinder", Pose)
    monkeypatch.setattr(viewpoints, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    row = viewpoints.capture(0, "A")
    assert row.bpm is None and row.reason == "need more data"
