import json
import math

import cv2
import numpy as np
import pytest

from ostinato import rover_demo
from ostinato.demo import BPM
from ostinato.rover import KEEP_OUT, STOP, State
from ostinato.rover_demo import RoverDemo


def test_simulated_run_moves_to_a_second_view_and_measures():
    demo, states = RoverDemo(), []
    while not demo.done and demo.t < 120:
        demo.step()
        states.append((demo.mission.view, demo.mission.state))
        if demo.frame is not None:
            assert demo.drive == STOP  # never measures while moving
        assert demo.robot.setup.body.distance(demo.base.pose.x, demo.base.pose.y) >= KEEP_OUT
    assert (0, State.MEASURING) in states and demo.mission.view == 1
    assert demo.mission.assessor.decision.bpm == pytest.approx(BPM, abs=1)
    assert "simulated" in demo.status()[0]


def test_screen_shows_every_state(monkeypatch):
    drawn = []
    real = rover_demo.ImageDraw.ImageDraw.text
    monkeypatch.setattr(
        rover_demo.ImageDraw.ImageDraw,
        "text",
        lambda self, xy, text, **k: (drawn.append(text), real(self, xy, text, **k)),
    )
    demo = RoverDemo()
    for i in range(330):
        demo.step()
        if i % 40 == 0:
            screen = demo.render()
            assert screen.shape == (rover_demo.H, rover_demo.W, 3) and screen.dtype == np.uint8
    assert rover_demo.LABEL in drawn
    assert any("driving" in t for t in drawn) and any("measuring" in t for t in drawn)


def test_window_runs_and_quits(monkeypatch):
    shown = []
    for name in ("namedWindow", "resizeWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "imshow", lambda title, image: shown.append(image))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    keys = iter([255, ord("r"), 255, ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys))
    rover_demo.main([])
    assert len(shown) == 4


def test_drives_on_its_own_estimate_and_corrects_it_with_markers():
    demo, gaps, used = RoverDemo(seed=3), [], 0
    while not demo.done and demo.t < 120:
        demo.step()
        used += len(demo.seen)
        e, p = demo.robot.localizer.pose, demo.base.pose
        gaps.append(math.dist((e.x, e.y), (p.x, p.y)))
    assert used > 20 and max(gaps) < 0.2 and demo.measured
    assert "Position known" in demo.position()
    # The wheels stop when the robot program goes quiet.
    demo.wheels.run(demo.t + 1.0, 0.05)
    assert demo.wheels.speeds == (0, 0)


def test_asks_at_the_blocked_view_then_moves_on():
    demo, asked = RoverDemo(), []
    while not demo.done and demo.t < 150:
        demo.step()
        if demo.asking:
            asked.append((demo.mission.view, demo.drive))
            assert "raise a hand" in demo.status()[0]
    assert asked and {view for view, _ in asked} == {0}
    assert all(drive == STOP for _, drive in asked)
    assert demo.measured and demo.mission.view == 1


def test_waits_for_the_drawn_wobble_to_die_down():
    demo, settling = RoverDemo(), []
    while demo.mission.state is not State.MEASURING and demo.t < 60:
        demo.step()
        if demo.mission.state is State.SETTLING:
            settling.append((demo.t, demo.shaking, demo.status()[0]))
            assert demo.drive == STOP
    assert demo.mission.state is State.MEASURING
    start, end = settling[0][0], settling[-1][0]
    shook = [t for t, shaking, _ in settling if shaking]
    assert shook and shook[0] - start < 0.2  # from the start
    # 8 px dies below the limit within about 2 s, then 2 s more of stillness.
    assert 1.0 < shook[-1] - start < 3.0
    assert end - shook[-1] >= 2.0 - 0.1
    assert any("camera still shaking" in headline for _, shaking, headline in settling if shaking)


def test_says_when_it_goes_backwards():
    from ostinato.rover import Drive

    demo = RoverDemo()
    demo.step()
    assert demo.mission.state is State.DRIVING
    demo.drive = Drive(-0.2, 0.0)
    headline, detail, _ = demo.status()
    assert headline == "View 1 of 3: backwards at 0.2 m/s" and "camera on the person" in detail
    demo.drive = Drive(0.3, 0.0)
    assert demo.status()[0] == "View 1 of 3: driving at 0.3 m/s"


def test_drives_a_room_from_a_setup_file(tmp_path):
    import json
    from pathlib import Path

    from ostinato.rover import clearance
    from ostinato.setup_file import Setup

    example = json.loads((Path(__file__).parent.parent / "docs" / "room.example.json").read_text())
    path = tmp_path / "room.json"
    path.write_text(json.dumps({**example, "start": [1.5, -2.2, 90], "obstacles": [[1.3, -0.6, 0.15]]}))
    setup = Setup.load(path)
    demo = RoverDemo(setup=setup)
    while not demo.done and demo.t < 250:
        demo.step()
        p = demo.base.pose
        assert (
            setup.body.distance(p.x, p.y) >= KEEP_OUT and clearance([(p.x, p.y)] * 2, setup.obstacles) > 0.2
        )
        if round(demo.t / rover_demo.DT) % 300 == 0:
            assert demo.render().shape == (rover_demo.H, rover_demo.W, 3)
    measured = [view for _, state, view in demo.mission.log if state == "measuring"]
    assert measured == [0, 1] and demo.robot.person_problem is None
    assert demo.status()[0].endswith("(simulated)")


def test_command_takes_a_setup_file(tmp_path):
    bad = tmp_path / "room.json"
    bad.write_text("{}")
    with pytest.raises(SystemExit):
        rover_demo.main(["--setup", str(bad)])


def test_a_simulated_run_can_be_logged_and_replayed(tmp_path, capsys):
    from pathlib import Path

    from ostinato import robot

    example = str(Path(__file__).parent.parent / "docs" / "room.example.json")
    log = tmp_path / "sim.jsonl"
    rover_demo.main(["--setup", example, "--log", str(log), "--no-window"])
    assert "simulated: " in capsys.readouterr().out
    robot.main(["--setup", example, "--replay", str(log)])
    out = capsys.readouterr().out
    assert out.startswith("Simulated run: no rover was driven.") and "Ended done:" in out
    with pytest.raises(SystemExit):
        rover_demo.main(["--log", str(tmp_path / "other.jsonl")])  # needs --setup
    with pytest.raises(SystemExit):
        rover_demo.main(["--setup", example, "--log", str(log), "--no-window"])  # never overwrites


def test_driving_made_up_rooms(capsys):
    from ostinato.rooms import random_room, survey

    room = random_room(np.random.default_rng(1))
    assert room["views"] == "auto" and set(room) >= {"start", "person", "markers", "camera"}
    tally = survey(6, seed=7)
    assert sum(tally.values()) == 6 and tally["unsafe"] == 0
    assert "6 rooms:" in capsys.readouterr().out
    rover_demo.main(["--random", "2"])
    assert "2 rooms:" in capsys.readouterr().out


def test_the_simulated_sensors_see_the_furniture(tmp_path):
    from ostinato.motors import parse
    from ostinato.setup_file import Setup

    room = {"track": 0.27, "ticks_per_meter": 2000, "start": [2.5, 0, 180], "person": [0, 0],
            "views": [90], "markers": {"1": [0, 3.4]}, "obstacles": [[1.5, 0, 0.3]]}  # fmt: skip
    path = tmp_path / "room.json"
    path.write_text(json.dumps(room))
    demo = RoverDemo(seed=1, setup=Setup.load(path), quick=True)
    demo.wheels.run(0.0, rover_demo.DT)
    report = parse(demo.wheels.read().strip())
    assert report.front == pytest.approx(0.7, abs=0.05)  # 1 m to its middle, 0.3 m round; put down roughly
    assert report.rear == rover_demo.SONAR_RANGE  # nothing behind, as far as it reads


def test_once_it_starts_looking_for_a_marker_it_turns_until_sure_or_once_round(tmp_path):
    # A made-up room where, just sure enough after each small turn, it used to turn a
    # little at a time for minutes and miss its first view.
    from ostinato.rooms import random_room
    from ostinato.setup_file import Setup

    rng = np.random.default_rng(7)
    rooms = [random_room(rng) for _ in range(42)]
    path = tmp_path / "room.json"
    path.write_text(json.dumps(rooms[41]))
    setup = Setup.load(path)
    demo = RoverDemo(seed=41, setup=setup, quick=True)
    while not demo.done and demo.t < 600:
        demo.step()
    # Its second view, with four markers all on one wall, it may not reach sure enough.
    measured = [t for t, state, view in demo.mission.log if state == State.MEASURING.value and view == 0]
    assert measured and measured[0] < 150


def test_held_short_of_a_view_by_the_guard_it_measures_there(tmp_path):
    # A made-up room where, 9 cm from its first view and unsure by 15 cm, the guard would
    # not let it nearer the person, and it gave the view up as blocked.
    from ostinato.rooms import random_room
    from ostinato.setup_file import Setup

    rng = np.random.default_rng(7)
    rooms = [random_room(rng) for _ in range(70)]
    path = tmp_path / "room.json"
    path.write_text(json.dumps(rooms[69]))
    setup = Setup.load(path)
    demo = RoverDemo(seed=69, setup=setup, quick=True)
    while not demo.done and demo.t < 600:
        demo.step()
    visited = {view for _, state, view in demo.mission.log if state == State.MEASURING.value}
    assert visited == set(range(len(setup.views)))
