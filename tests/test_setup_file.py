"""The setup file: loading it, checking it, suggesting views, and drawing it."""

import json
import math
from pathlib import Path

import pytest
from test_robot import ROOM, setup_with  # shared with the rover's tests

from ostinato.robot import Setup, check_setup, main
from ostinato.rover import wrap


@pytest.fixture(name="setup")
def example_setup(tmp_path):
    path = tmp_path / "room.json"
    path.write_text(json.dumps(ROOM))
    return Setup.load(path)


@pytest.mark.parametrize(
    "change",
    [
        {"track": 0},
        {"track": "wide"},
        {"start": [1, 2]},
        {"person": [0, "x"]},
        {"views": []},
        {"markers": {}},
        {"markers": {"a": [0, 0]}},
        {"markers": {"1": [0, 1e400]}},
        {"camera": {"zoom": 2}},
        {"camera": {"fov": 200}},
        {"ticks_per_meter": -1},
    ],
)
def test_bad_setup(tmp_path, change):
    path = tmp_path / "room.json"
    path.write_text(json.dumps({**ROOM, **change}).replace("Infinity", "1e400"))
    with pytest.raises(ValueError):
        Setup.load(path)


def test_setup_units(setup):
    assert setup.start.heading == pytest.approx(math.radians(143))
    assert setup.views == pytest.approx([math.radians(30), math.radians(150)])
    assert setup.camera.pitch == 20 and setup.markers[2] == (3.0, 0.0)


def test_camera_height_is_checked(tmp_path):
    path = tmp_path / "room.json"
    for height in (0.1, 3, "high"):
        path.write_text(json.dumps({**ROOM, "camera": {"fov": 70, "height": height}}))
        with pytest.raises(ValueError):
            Setup.load(path)


def test_setup_check(tmp_path):

    errors, warnings = check_setup(setup_with(tmp_path))
    assert errors == [] and all(
        "only marker" in w
        or "without a facing" in w
        or "no battery_low" in w
        or "no head direction" in w
        or "no camera height" in w
        or "markers: in made-up rooms" in w
        for w in warnings
    )
    assert any("markers 1, 2, 3, 4 without a facing" in w for w in warnings)
    assert any("no camera height" in w for w in warnings)  # the test room gives none
    errors, _ = check_setup(setup_with(tmp_path, start=[0.8, 0, 0]))
    assert any("start is 0.80 m" in e for e in errors)
    errors, _ = check_setup(setup_with(tmp_path, markers={"1": [5, 0]}))
    assert [e for e in errors if "sees no marker" in e] and len(errors) == 2
    errors, _ = check_setup(setup_with(tmp_path, markers={**ROOM["markers"], "5": [1.3, 0]}))
    assert any("marker 5 is on the rover's path" in e for e in errors)
    # Or on the wider way round between views.
    errors, _ = check_setup(setup_with(tmp_path, markers={**ROOM["markers"], "5": [0, 1.55]}))
    assert any("marker 5 is on the rover's path" in e for e in errors)
    _, warnings = check_setup(setup_with(tmp_path, views=[30, 40]))
    assert any("within 20 degrees" in w for w in warnings)
    # A marker too small in the picture does not count.
    errors, _ = check_setup(setup_with(tmp_path, markers={"4": [-9, 0], "2": [9, 0]}))
    assert sum("sees no marker" in e for e in errors) == 2


def test_setup_check_knows_which_way_markers_face(tmp_path):

    # View 1 sees only marker 4, 4.1 m away, nearly straight on when it faces +x.
    def marker_4(facing):
        markers = {**ROOM["markers"], "4": [-3, 0, facing]}
        return check_setup(setup_with(tmp_path, markers=markers))

    errors, warnings = marker_4(0)
    assert errors == [] and any("markers 1, 2, 3 without" in w for w in warnings)
    assert marker_4(50)[0] == []  # turned 41 degrees from view 1: still read
    for facing in (60, 180):  # turned 51 degrees, too far at 4.1 m; or backwards
        errors, _ = marker_4(facing)
        assert [e for e in errors if "view 1 sees no marker" in e]
    setup = setup_with(tmp_path, markers={"4": [-3, 0, 90], "2": [3, 0]})
    assert setup.markers == {4: (-3.0, 0.0), 2: (3.0, 0.0)} and setup.facings == {4: math.pi / 2}
    for bad in ([-3, 0, 90, 1], [-3, 0, 1e400]):
        with pytest.raises(ValueError, match="setup file"):
            setup_with(tmp_path, markers={"4": bad})


def test_the_example_room_is_complete_and_passes(capsys):

    path = Path(__file__).parent.parent / "docs" / "room.example.json"
    setup = Setup.load(path)
    assert set(setup.facings) == set(setup.markers) and setup.lens_height == 0.8
    assert check_setup(setup) == ([], [])
    main(["--setup", str(path), "--check"])
    out = capsys.readouterr().out
    assert "No problems found." in out
    assert "start reads marker 3\nview 1 reads markers 1, 2\nview 2 reads markers 3, 4" in out
    assert "Views this room suits best: 0, 180; the file has 30, 150" in out


def test_setup_knows_how_the_person_lies(tmp_path):

    setup = setup_with(tmp_path, person=[0, 0, 90])
    assert setup.person == (0.0, 0.0) and setup.head == pytest.approx(math.pi / 2)
    errors, warnings = check_setup(setup)
    assert errors == [] and not any("head direction" in w for w in warnings)
    # Started 1.5 m beyond the feet: 0.4 m from them.
    errors, _ = check_setup(setup_with(tmp_path, person=[0, 0, 90], start=[0, -1.5, 0]))
    assert any("start is 0.40 m from the person" in e for e in errors)
    # A view straight past the head or the feet sees the chest end on.
    _, warnings = check_setup(setup_with(tmp_path, person=[0, 0, 90], views=[80, 30, -100]))
    assert any("view 1 is beyond the head" in w for w in warnings)
    assert any("view 3 is beyond the feet" in w for w in warnings)
    for bad in ([0, 0, 90, 1], [0, 0, 1e400], [0]):
        with pytest.raises(ValueError, match="setup file"):
            setup_with(tmp_path, person=bad)


def test_setup_check_knows_the_furniture(tmp_path):

    example = json.loads((Path(__file__).parent.parent / "docs" / "room.example.json").read_text())

    def check(obstacles, **change):
        path = tmp_path / "room.json"
        path.write_text(json.dumps({**example, "obstacles": obstacles, **change}))
        return check_setup(Setup.load(path))

    assert check([]) == ([], [])
    # Facing away from every marker at the start.
    _, warnings = check([], start=[2.4, 0.3, 0])
    assert any("sees no marker from the start" in w for w in warnings)
    # A sofa between view 1 and both its markers hides them.
    errors, _ = check([[-1.6, -0.33, 0.7]])
    assert any("view 1 sees no marker" in e for e in errors)
    # A box where the rover is put down.
    errors, _ = check([[2.4, 0.4, 0.2]])
    assert any("start is inside or within 0.35 m of furniture" in e for e in errors)
    # A table where view 2 should be.
    errors, _ = check([[-1.3, 0.8, 0.3]])
    assert any("view 2 is too near an obstacle" in e for e in errors)
    # Starting below the feet, a box on the short way up to view 1: it goes round the other side.
    below = {"start": [1.5, -2.2, 90]}
    assert check([], **below) == ([], [])
    errors, warnings = check([[1.3, -0.6, 0.15]], **below)
    assert errors == [] and any("short way to view 1 passes an obstacle" in w for w in warnings)
    # Going round clockwise it goes backwards, so the camera still faces the markers.
    assert not any("no marker in view" in w for w in warnings)
    # A camera looking straight ahead faces the walls whichever way it goes round, and
    # without the marker beyond the head, sees none on the way.
    four = {n: m for n, m in example["markers"].items() if n != "5"}
    _, warnings = check([[1.3, -0.6, 0.15]], **below, camera={**example["camera"], "pan": 0}, markers=four)
    assert any("with no marker in view" in w for w in warnings)
    # Boxes on both ways round: it goes round wider, outside them.
    errors, warnings = check([[1.3, -0.6, 0.15], [-1.3, -0.3, 0.15]], **below)
    assert errors == [] and any("to pass the furniture, it goes" in w for w in warnings)
    # Sofas too wide to pass at any distance, either way.
    errors, _ = check([[1.6, -0.6, 0.6], [-1.6, -0.3, 0.6]], **below)
    assert any("way to view 1 passes an obstacle whichever way" in e for e in errors)
    for bad in ([[0, 0]], [[0, 0, 0]], [[0, 0, 1e400]]):
        with pytest.raises(ValueError, match="setup file"):
            check(bad)


def test_map_of_the_setup(tmp_path, capsys):
    from PIL import Image

    from ostinato import room_map

    example = Path(__file__).parent.parent / "docs" / "room.example.json"
    picture = tmp_path / "room.png"
    main(["--setup", str(example), "--check", "--map", str(picture)])
    assert "Map saved" in capsys.readouterr().out
    image = Image.open(picture).convert("RGB")
    setup = Setup.load(example)
    left, _, right, top = room_map.bounds(setup)
    scale = room_map.SIZE / (right - left)
    # The chest is drawn where the file says.
    chest = image.getpixel((round((0 - left) * scale), round((top - 0) * scale)))
    assert chest == (186, 140, 104)
    # A green line from each view to each marker it can read.
    from ostinato.setup_file import visible_markers
    from ostinato.ui import GREEN

    x, y = setup.body.around(setup.views[0], 1.25)
    assert sorted(visible_markers(setup, x, y, math.atan2(-y, -x))) == [1, 2]
    assert GREEN in {color for _, color in image.getcolors(1 << 20)}
    # Problems are listed below it; the picture grows to fit them.
    taller = room_map.draw(setup, ["one", "two"], ["three"])
    assert taller.height == image.height + 3 * 26
    with pytest.raises(SystemExit):
        main(["--setup", str(example), "--check", "--map", str(picture)])  # never overwrites
    with pytest.raises(SystemExit):
        main(["--setup", str(example), "--map", str(tmp_path / "other.png")])  # only with --check


def test_check_command(tmp_path, capsys):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(ROOM))
    main(["--setup", str(good), "--check"])
    assert "No problems found." in capsys.readouterr().out
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**ROOM, "markers": {"1": [5, 0]}}))
    with pytest.raises(SystemExit):
        main(["--setup", str(bad), "--check"])
    assert "Problem: view 1 sees no marker" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--setup", str(good)])


def test_the_measuring_guide_matches_the_example_room():
    docs = Path(__file__).parent.parent / "docs"
    guide = (docs / "MEASURING.md").read_text()
    setup = Setup.load(docs / "room.example.json")
    # "A marker on the wall at -x facing back into the room faces 0"
    assert setup.markers[2][0] < 0 and setup.facings[2] == 0 and "faces 0" in guide
    # "Facing the person from the +x side: 180"
    assert setup.start.x > 0 and setup.start.heading == pytest.approx(math.pi) and "+x side: 180" in guide
    # "Lying along +y with the head that way: 90"
    assert setup.head == pytest.approx(math.pi / 2) and "head that way: 90" in guide


def test_map_marks_where_the_route_is_blind(tmp_path):
    from ostinato import room_map

    example = json.loads((Path(__file__).parent.parent / "docs" / "room.example.json").read_text())

    def colors(room):
        path = tmp_path / "room.json"
        path.write_text(json.dumps(room))
        return {color for _, color in room_map.draw(Setup.load(path)).getcolors(1 << 20)}

    assert room_map.RED not in colors(example)  # the check notes no blind stretch here
    four = {n: m for n, m in example["markers"].items() if n != "5"}
    blind = {**example, "person": [0, 0], "views": [355, 195], "markers": four}
    assert room_map.RED in colors(blind)  # 2.3 m with no marker in view


def test_suggested_views_suit_the_room(tmp_path):
    from ostinato.setup_file import check_setup, suggest_views

    example = json.loads((Path(__file__).parent.parent / "docs" / "room.example.json").read_text())
    for change in ({}, {"obstacles": [[-1.3, 0.2, 0.3]]}, {"person": [0, 0, 0]}, {"person": [0, 0]}):
        room = {**example, **change}
        path = tmp_path / "room.json"
        path.write_text(json.dumps(room))
        views = suggest_views(Setup.load(path))
        assert len(views) == 2 and abs(wrap(math.radians(views[0] - views[1]))) >= math.radians(60)
        path.write_text(json.dumps({**room, "views": views}))
        errors, warnings = check_setup(Setup.load(path))
        assert errors == [] and not any("beyond the head" in w or "beyond the feet" in w for w in warnings)
    # No markers anywhere useful: nothing to suggest.
    path.write_text(json.dumps({**example, "markers": {"1": [20, 20]}}))
    assert suggest_views(Setup.load(path)) == []


def test_views_auto_uses_the_suggested_views(tmp_path, capsys):
    from ostinato.setup_file import check_setup, suggest_views

    example = json.loads((Path(__file__).parent.parent / "docs" / "room.example.json").read_text())
    path = tmp_path / "room.json"
    path.write_text(json.dumps({**example, "views": "auto"}))
    setup = Setup.load(path)
    assert setup.auto_views and [round(math.degrees(v)) % 360 for v in setup.views] == suggest_views(setup)
    assert check_setup(setup)[0] == []
    main(["--setup", str(path), "--check"])
    assert 'Views chosen for this room ("auto"): 0, 180' in capsys.readouterr().out
    path.write_text(json.dumps({**example, "views": "auto", "markers": {"1": [20, 20]}}))
    with pytest.raises(ValueError, match="no viewpoint sees a marker"):
        Setup.load(path)
    path.write_text(json.dumps({**example, "views": "somewhere"}))
    with pytest.raises(ValueError, match="setup file"):
        Setup.load(path)


@pytest.mark.parametrize(
    "change,words",
    [
        ({"markers": [[1, 2, 3]]}, '"markers" must look like {"1": [x, y, facing], ...}'),
        ({"person": None}, '"person" is missing'),
        ({"start": "2.4, 0.3, 180"}, '"start" must look like [x, y, heading]'),
        ({"views": 30}, '"views" is a list of degrees, or "auto"'),
        ({"camera": {"fov": 70, "height": "0.8m"}}, "a number could not be read"),
        ({"marker": {"1": [0, 3]}}, 'unknown entry "marker"; did you mean "markers"?'),
        ({"obstacle": [[1, 2, 0.3]]}, 'unknown entry "obstacle"; did you mean "obstacles"?'),
        ({"markers": {"1": [0, 3000], "2": [3000, 0]}}, "are these numbers in millimeters?"),
    ],
)
def test_setup_file_mistakes_are_named_plainly(tmp_path, change, words):
    room = {**ROOM, **change}
    room = {k: v for k, v in room.items() if v is not None}
    path = tmp_path / "room.json"
    path.write_text(json.dumps(room))
    with pytest.raises(ValueError) as error:
        Setup.load(path)
    assert str(error.value).startswith("setup file: ") and words in str(error.value)


def test_angles_in_radians_are_noticed(tmp_path):
    from ostinato.setup_file import check_setup

    example = json.loads((Path(__file__).parent.parent / "docs" / "room.example.json").read_text())
    radians = {**example, "start": [2.4, 0.3, 3.14], "person": [0, 0, 1.57], "views": [0.52, 2.62],
               "markers": {"1": [-2.5, -1.4, 0.52], "2": [-3.0, 0.0, 0], "3": [2.5, -1.4, 2.62], "4": [3.0, 0.0, 3.14]}}  # fmt: skip
    path = tmp_path / "room.json"
    path.write_text(json.dumps(radians))
    _, warnings = check_setup(Setup.load(path))
    assert any("are they in radians?" in w for w in warnings)
    assert not any(
        "radians" in w
        for w in check_setup(Setup.load(Path(__file__).parent.parent / "docs" / "room.example.json"))[1]
    )


def test_the_schema_matches_the_loader():
    """docs/room.schema.json, for editors, lists exactly the entries the loader knows,
    requires exactly the ones it requires, and the example room uses it."""
    from ostinato.setup_file import ENTRIES

    docs = Path(__file__).parent.parent / "docs"
    schema = json.loads((docs / "room.schema.json").read_text())
    assert set(schema["properties"]) == set(ENTRIES)
    assert set(schema["required"]) == {k for k, needed in ENTRIES.items() if needed}
    camera = set(schema["properties"]["camera"]["properties"])
    assert camera == {"calibration", "fov", "pitch", "pan", "height"}
    assert json.loads((docs / "room.example.json").read_text())["$schema"] == "room.schema.json"


def test_warns_when_the_distance_sensors_may_stop_it_beside_furniture(tmp_path):
    # A made-up room: going on from view 1, the rover heads toward a table it passes
    # clear of, but near enough ahead that its front sensor would stop it.
    room = {"track": 0.27, "ticks_per_meter": 2000, "start": [-0.94, 2.53, 290.4], "person": [0, 0],
            "views": [30, 150], "camera": {"fov": 70, "pitch": 20, "height": 0.8, "pan": 90.0},
            "markers": {"1": [-3.13, 1.57, 333.3], "2": [-3.3, -1.17, 19.6], "3": [-1.23, 3.28, 290.6],
                        "4": [3.38, 0.91, 195.1], "5": [2.54, -2.41, 136.5]},
            "obstacles": [[1.23, -1.68, 0.21], [1.51, 1.48, 0.32], [-3.09, 0.75, 0.37]]}  # fmt: skip
    path = tmp_path / "room.json"
    path.write_text(json.dumps(room))
    errors, warnings = check_setup(Setup.load(path))
    assert not errors
    assert any("distance sensors may stop the rover" in w and "view 2" in w for w in warnings)
    # Without the table, no such warning.
    path.write_text(json.dumps({**room, "obstacles": room["obstacles"][:1] + room["obstacles"][2:]}))
    assert not any("distance sensors" in w for w in check_setup(Setup.load(path))[1])


def test_a_room_with_few_markers_gets_a_note(tmp_path):
    few = check_setup(setup_with(tmp_path))[1]  # four markers
    assert any(w.startswith("4 markers: in made-up rooms") and "1 time in 15" in w for w in few)
    five = {str(n): [3 * math.cos(a), 3 * math.sin(a)] for n, a in enumerate((0.3, 1.5, 2.7, 3.9, 5.1), 1)}
    assert not any(
        "markers: in made-up rooms" in w for w in check_setup(setup_with(tmp_path, markers=five))[1]
    )


def test_views_auto_says_why_it_found_none(tmp_path):
    example = json.loads((Path(__file__).parent.parent / "docs" / "room.example.json").read_text())

    def load(**change):
        path = tmp_path / "room.json"
        path.write_text(json.dumps({**example, "views": "auto", **change}))
        return Setup.load(path)

    # Put down on a stool: every way out passes it, but it is the start that is wrong.
    with pytest.raises(ValueError, match="the start is inside or within 0.35 m of furniture"):
        load(obstacles=[[2.4, 0.3, 0.2]])
    # Penned in by posts round the start, though clear of them.
    with pytest.raises(ValueError, match="furniture blocks every way from the start"):
        posts = [i * math.pi / 4 for i in range(8)]  # 0.55 m from the start, 0.17 m gaps between
        load(obstacles=[[2.4 + 0.75 * math.cos(a), 0.3 + 0.75 * math.sin(a), 0.2] for a in posts])


def test_check_says_why_it_has_no_views_to_suggest(tmp_path, capsys):
    # Views given in the file, and the rover put down on a stool: the check's summary
    # names the start, as the problem does, not views out of reach.
    example = json.loads((Path(__file__).parent.parent / "docs" / "room.example.json").read_text())
    path = tmp_path / "room.json"
    path.write_text(json.dumps({**example, "obstacles": [[2.4, 0.3, 0.2]]}))
    with pytest.raises(SystemExit):
        main(["--setup", str(path), "--check"])
    out = capsys.readouterr().out
    assert "No better views to suggest: the start is inside or within 0.35 m of furniture" in out
    assert "Problem: the start is inside" in out
