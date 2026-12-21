"""Rehearsing a room with a webcam, before any rover exists."""

import math
import time
from pathlib import Path

import pytest
from test_robot import Camera, Finder  # shared with the rover's tests

from ostinato.localize import Sighting
from ostinato.robot import Setup
from ostinato.rover import Pose, wrap


def pixel_of(setup, pose, x, y):
    """Where a point on the person's chest height appears, from `pose`."""
    from test_localize import project

    from ostinato.robot import CHEST_HEIGHT

    look = pose.heading + math.radians(setup.camera.pan)
    dx, dy = x - pose.x, y - pose.y
    ahead = dx * math.cos(look) + dy * math.sin(look)
    right = dx * math.sin(look) - dy * math.cos(look)
    return project(setup.camera, right, ahead, setup.lens_height - CHEST_HEIGHT)


def test_rehearsal_compares_the_picture_with_the_file(tmp_path):
    from ostinato.robot import rehearsal, view_pose

    setup = Setup.load(Path(__file__).parent.parent / "docs" / "room.example.json")
    pose = view_pose(setup, 1)
    # The camera, looking left, faces the chest.
    toward = math.atan2(-pose.y, -pose.x)
    assert wrap(toward - pose.heading) == pytest.approx(math.radians(setup.camera.pan))
    assert setup.body.distance(pose.x, pose.y) == pytest.approx(1.25, abs=1e-6)
    # Marker 2 seen exactly where expected, 1 seen 10% too far; 9 is not in the file.
    expect = {}
    for n in (1, 2):
        mx, my = setup.markers[n]
        expect[n] = Sighting(
            n,
            math.dist((pose.x, pose.y), (mx, my)),
            wrap(math.atan2(my - pose.y, mx - pose.x) - pose.heading),
        )
    seen = [expect[2], Sighting(1, expect[1].distance * 1.1, expect[1].bearing), Sighting(9, 2.0, 1.5)]
    chest = pixel_of(setup, pose, 0.0, 0.1)
    shoulders, hips = pixel_of(setup, pose, 0.0, 0.2), pixel_of(setup, pose, 0.0, -0.3)
    lines = rehearsal(setup, pose, seen, chest, (shoulders, hips))
    text = "\n".join(lines)
    by_marker = {line.split(":")[0]: line for line in lines}
    assert "+0% and +0 degrees off" in by_marker["marker 2"]
    assert "+10% and +0 degrees off" in by_marker["marker 1"]
    # 10% too far at 4.3 m is 0.43 m: shown where it seems to be.
    assert (
        "it appears to be at (" in by_marker["marker 1"]
        and "the file says (-2.50, -1.40)" in by_marker["marker 1"]
    )
    assert "appears" not in by_marker["marker 2"]
    assert "marker 9: seen, but not in the setup file" in text
    assert "0.10 m from where the file says" in text and "rover would stop" not in text
    assert "lying: +0 degrees from the file" in text
    # Nothing seen: markers in view are missed, the person is not seen.
    lines = rehearsal(setup, pose, [])
    assert (
        any(line.startswith("marker 1: not seen, expected at") for line in lines)
        and "person: not seen" in lines
    )
    turned = Setup(**{**setup.__dict__, "facings": {**setup.facings, 1: setup.facings[1] + math.pi}})
    assert any(
        line.startswith("marker 1: not seen, too far, or turned too far away")
        for line in rehearsal(turned, pose, [])
    )
    sofa = Setup(**{**setup.__dict__, "obstacles": [(-1.6, -0.33, 0.7)]})
    hidden = rehearsal(sofa, pose, [])
    assert any(line.startswith("marker 1: not seen, hidden behind furniture") for line in hidden)
    far = rehearsal(setup, pose, [], pixel_of(setup, pose, 0.5, 0.0))
    assert any("more than 0.25 m, so the rover would stop" in line for line in far)
    with pytest.raises(ValueError):
        view_pose(setup, 3)
    assert view_pose(setup, 0) == setup.start


def test_rehearsal_places_the_camera_from_the_markers():
    from ostinato.robot import fix_from_markers, rehearsal, view_pose

    setup = Setup.load(Path(__file__).parent.parent / "docs" / "room.example.json")
    expected = view_pose(setup, 1)

    def seen_from(pose, numbers=(1, 2)):
        out = []
        for n in numbers:
            mx, my = setup.markers[n]
            bearing = wrap(math.atan2(my - pose.y, mx - pose.x) - pose.heading)
            out.append(Sighting(n, math.dist((pose.x, pose.y), (mx, my)), bearing))
        return out

    # Where it should be: found exactly.
    fix = fix_from_markers(setup, expected, seen_from(expected))
    assert math.dist((fix.x, fix.y), (expected.x, expected.y)) < 1e-4
    # Stood 0.3 m off and turned 5 degrees: found, and said.
    really = Pose(expected.x + 0.3, expected.y, expected.heading + math.radians(5))
    fix = fix_from_markers(setup, expected, seen_from(really))
    assert math.dist((fix.x, fix.y), (really.x, really.y)) < 1e-4
    line = next(x for x in rehearsal(setup, expected, seen_from(really)) if x.startswith("position"))
    assert "0.30 m and +5 degrees" in line and "check where the camera stands" in line
    ok = next(x for x in rehearsal(setup, expected, seen_from(expected)) if x.startswith("position"))
    assert "0.00 m and +0 degrees" in ok and "check" not in ok
    # One marker cannot place it.
    assert fix_from_markers(setup, expected, seen_from(expected, (1,))) is None
    lines = rehearsal(setup, expected, seen_from(expected, (1,)))
    assert any(x.startswith("position: two markers are needed") for x in lines)


def test_rehearse_command(monkeypatch, capsys, tmp_path):
    import cv2

    from ostinato import app, chest, robot

    monkeypatch.setattr(chest, "PoseFinder", Finder)
    monkeypatch.setattr(app, "open_camera", lambda index: Camera(70, each=lambda n: time.sleep(0.02)))
    for name in ("imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: 255)
    example = str(Path(__file__).parent.parent / "docs" / "room.example.json")
    robot.main(["--setup", example, "--rehearse", "2"])
    out = capsys.readouterr().out
    assert "Stand the camera at view 2" in out and "Nothing moves" in out
    assert "pictures/s, picture" in out and "person: not seen" in out
    assert "The camera stopped" in out  # the fake camera runs out
    with pytest.raises(SystemExit):
        robot.main(["--setup", example, "--rehearse", "5"])


def test_rehearse_every_view_in_turn(monkeypatch, capsys):
    import cv2

    from ostinato import app, chest, robot

    monkeypatch.setattr(chest, "PoseFinder", Finder)
    monkeypatch.setattr(app, "open_camera", lambda index: Camera(200, each=lambda n: time.sleep(0.005)))
    for name in ("imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    presses = iter([255] * 30 + [ord("n")] + [255] * 30 + [ord("n")] + [255] * 30 + [ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(presses, 255))
    example = str(Path(__file__).parent.parent / "docs" / "room.example.json")
    robot.main(["--setup", example, "--rehearse", "all"])
    out = capsys.readouterr().out
    for where in ("the start", "view 1", "view 2"):
        assert f"Stand the camera at {where}" in out
    assert "N goes to the next place" in out
    summary = out.split("Summary, as last seen:")[1]
    assert "  start: " in summary and "  view 1: " in summary and "  view 2: " in summary
    for bad in ("x", "7"):
        with pytest.raises(SystemExit):
            robot.main(["--setup", example, "--rehearse", bad])


def test_rehearsal_says_when_the_person_cannot_be_placed():
    from ostinato.robot import rehearsal, view_pose

    setup = Setup.load(Path(__file__).parent.parent / "docs" / "room.example.json")
    pose = view_pose(setup, 1)
    # Without the camera's height, a person in the picture cannot be put on the floor.
    flat = Setup(**{**setup.__dict__, "lens_height": None})
    assert "person: give the camera height in the setup file to check where they are" in rehearsal(
        flat, pose, [], (320.0, 400.0)
    )
    # Seen above the horizon, the chest would be past the floor's far edge.
    assert "person: seen, but too far up the picture to place" in rehearsal(setup, pose, [], (320.0, 0.0))


def test_a_camera_giving_another_size_says_both_sizes(capsys):
    import numpy as np

    from ostinato.robot import rehearse

    setup = Setup.load(Path(__file__).parent.parent / "docs" / "room.example.json")

    class Small:
        def read(self):
            return True, np.zeros((480, 640, 3), np.uint8)

    rehearse(setup, 0, Small(), Finder())
    assert "gives 640 x 480 pictures, but the setup file's camera is 1280 x 720" in capsys.readouterr().out


def test_the_chest_is_a_quarter_of_the_way_from_shoulders_to_hips():
    from ostinato.localize import ground, place
    from ostinato.robot import CHEST_HEIGHT, torso, view_pose

    setup = Setup.load(Path(__file__).parent.parent / "docs" / "room.example.json")
    pose = view_pose(setup, 1)
    # An adult lying with the head toward +y: shoulders 0.12 m above the middle of the chest,
    # hips 0.38 m below it, each pair 0.4 m apart. Seen by a pose model as four points.
    points = [pixel_of(setup, pose, x, y) for y in (0.12, -0.38) for x in (-0.2, 0.2)]
    chest, (shoulders, hips) = torso(points)

    def found(pixel):
        return place(pose, ground(setup.camera, pixel, setup.lens_height - CHEST_HEIGHT))

    assert math.dist(found(chest), (0.0, 0.0)) < 0.03  # perspective: nearer parts look bigger
    assert found(shoulders) == pytest.approx((0.0, 0.12), abs=0.03)
    assert found(hips) == pytest.approx((0.0, -0.38), abs=0.03)
    # The middle of all four, near the navel, is half the allowed 0.25 m away.
    halfway = tuple(sum(c) / 4 for c in zip(*points))
    assert math.dist(found(halfway), (0.0, 0.0)) > 0.1


def test_rehearsal_reports_the_typical_pose_of_the_last_second():
    from ostinato.rehearse import typical

    good = ((640.0, 500.0), ((600.0, 480.0), (700.0, 540.0)))
    wild = ((10.0, 20.0), ((1200.0, 5.0), (3.0, 700.0)))
    # A wild guess in 3 of 10 pictures moves nothing.
    assert typical([good] * 7 + [wild] * 3) == good
    assert typical([]) == (None, None)
