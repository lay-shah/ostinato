import math

import pytest

from ostinato.bench import Bench, measure_distance
from ostinato.motors import seal


class FakeBoard:
    """A board with wiring faults to choose from, on a clock the bench controls."""

    def __init__(
        self,
        swapped=False,
        backward=False,
        no_watchdog=False,
        estop_wired=True,
        silent_sensor=False,
        no_battery=False,
        sensors_swapped=False,
    ):
        self.t, self.out = 0.0, b""
        self.fault = {
            "swapped": swapped,
            "backward": backward,
            "no_watchdog": no_watchdog,
            "estop_wired": estop_wired,
            "sensors_swapped": sensors_swapped,
        }
        self.silent = silent_sensor
        self.battery_mv = 0 if no_battery else 12150
        self.book = None  # which sensor a book is held in front of
        self.estop, self.armed, self.speeds, self.heard = False, False, (0, 0), -1.0
        self.ticks, self.next_report = [0.0, 0.0], 0.0

    def clock(self):
        return self.t

    def wait(self, seconds):
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t += 0.01
            if self.t - self.heard > 0.5 and not self.fault["no_watchdog"]:
                self.armed, self.speeds = False, (0, 0)
            if self.estop and self.fault["estop_wired"]:
                self.armed, self.speeds = False, (0, 0)
            left, right = self.speeds
            if self.fault["swapped"]:
                left, right = right, left
            if self.fault["backward"]:
                left = -left
            self.ticks[0] += left * 2 * 0.01  # 2 counts per mm
            self.ticks[1] += right * 2 * 0.01
            if self.t >= self.next_report:
                self.next_report += 0.05
                state = 2 if self.estop and self.fault["estop_wired"] else int(self.armed)
                front = -1 if self.silent else 800
                rear = 1500
                book = (
                    self.book
                    if not self.fault["sensors_swapped"]
                    else {"front": "rear", "rear": "front"}.get(self.book)
                )
                if book == "front" and front != -1:
                    front = 300
                elif book == "rear":
                    rear = 300
                ms = round(self.t * 1000)
                ticks = f"{int(self.ticks[0])},{int(self.ticks[1])}"
                self.out += seal(f"T,{ms},{ticks},{front},{rear},{state},{self.battery_mv}")

    def write(self, data):
        body = data.rstrip(b"\n")[:-5].decode()
        _, _, left, right = body.split(",")
        left, right = int(left), int(right)
        if self.estop and self.fault["estop_wired"]:
            return
        if self.armed or left == right == 0:
            self.armed, self.speeds, self.heard = True, (left, right), self.t

    def read(self):
        data, self.out = self.out, b""
        return data


def bench(board, answers=None, said=None):
    answers = answers or {}

    def ask(question):
        board.book = next(
            (side for side in ("front", "rear") if f"from the {side} distance" in question), None
        )
        if "Press the emergency stop" in question:
            board.estop = True
        elif "Release" in question:
            board.estop = False
        for key, answer in answers.items():
            if key in question:
                return answer
        return "yes"

    return Bench(
        board,
        0.27,
        ask=ask,
        say=(said.append if said is not None else lambda s: None),
        clock=board.clock,
        wait=board.wait,
    )


def test_a_good_board_passes():
    said = []
    assert bench(FakeBoard(), said=said).run()
    assert said[-1] == "All checks passed."
    assert any(s.startswith("PASS  battery reads 12.15 V") for s in said)
    assert (
        "PASS  the front sensor saw it, at 0.30 m" in said
        and "PASS  the rear sensor saw it, at 0.30 m" in said
    )
    rough = [float(s.split()[0]) for s in said if "counts per meter" in s]
    assert rough and all(r == pytest.approx(2000, rel=0.1) for r in rough)


@pytest.mark.parametrize(
    "fault,words",
    [
        ({"swapped": True}, "swapped"),
        ({"backward": True}, "counted backward"),
        ({"no_watchdog": True}, "do not drive it"),
        ({"estop_wired": False}, "does not see the emergency stop"),
        ({"silent_sensor": True}, "does not answer"),
        ({"no_battery": True}, "battery is not reported"),
        ({"sensors_swapped": True}, "they may be swapped"),
    ],
)
def test_finds_wiring_faults(fault, words):
    said = []
    assert not bench(FakeBoard(**fault), said=said).run()
    assert any(words in s for s in said if s.startswith("FAIL"))
    assert "Fix them before driving" in said[-1] or "FAIL" in said[-1]


def test_asks_about_direction():
    said = []
    assert not bench(FakeBoard(), {"left wheel turn forward": "no"}, said).run()
    assert any("left wheel turned the wrong way" in s for s in said)


def test_no_board():
    class Nothing:
        t = 0.0

        def clock(self):
            return self.t

        def wait(self, s):
            self.t += s

        def write(self, data):
            pass

        def read(self):
            return b""

    n, said = Nothing(), []
    assert not Bench(n, 0.27, ask=lambda q: "", say=said.append, clock=n.clock, wait=n.wait).run()
    assert "no reports" in said[-1]


def test_measures_counts_per_meter():
    board, said = FakeBoard(), []
    b = bench(board, said=said)

    def push(question):
        if "exactly" in question:
            board.ticks = [board.ticks[0] + 2000, board.ticks[1] + 1990]
            board.wait(0.1)
        return ""

    b.ask = push
    b.listen(0.5)
    left, right = measure_distance(b)
    assert (left, right) == (pytest.approx(2000, abs=2), pytest.approx(1990, abs=2))
    assert not any("differ" in s for s in said)
    assert math.isfinite(left)


@pytest.mark.parametrize("fault", [{}, {"no_watchdog": True}])
def test_the_bench_command(monkeypatch, fault):
    from ostinato import bench as command

    board, said = FakeBoard(**fault), []
    board.closed = False
    board.close = lambda: setattr(board, "closed", True)
    monkeypatch.setattr(command, "SerialPort", lambda name: board)
    monkeypatch.setattr(command, "Bench", lambda port, track: bench(port, said=said))
    if fault:
        with pytest.raises(SystemExit) as stopped:
            command.main(["--port", "/dev/fake"])
        assert stopped.value.code == 1
    else:
        command.main(["--port", "/dev/fake"])
        assert said[-1] == "All checks passed."
    assert board.closed  # the port is let go either way


def test_the_bench_command_without_pyserial(monkeypatch, capsys):
    import sys

    from ostinato import bench as command

    monkeypatch.setitem(sys.modules, "serial", None)  # as if not installed
    with pytest.raises(SystemExit) as stopped:
        command.main(["--port", "/dev/fake"])
    assert stopped.value.code == 1 and "pip install pyserial" in capsys.readouterr().err


@pytest.mark.parametrize("right", [1800, -2000])  # 10% short, and counted backward
def test_measuring_warns_when_the_wheels_disagree(right):
    board, said = FakeBoard(), []
    b = bench(board, said=said)

    def push(question):
        if "exactly" in question:
            board.ticks = [board.ticks[0] + 2000, board.ticks[1] + right]
            board.wait(0.1)
        return ""

    b.ask = push
    b.listen(0.5)
    measure_distance(b)
    assert any("differ by more than 5%" in s for s in said)


def test_the_bench_command_measures_when_asked(monkeypatch):
    from ostinato import bench as command

    board, measured = FakeBoard(), []
    board.close = lambda: None
    monkeypatch.setattr(command, "SerialPort", lambda name: board)
    monkeypatch.setattr(command, "Bench", lambda port, track: bench(port))
    monkeypatch.setattr(command, "measure_distance", measured.append)
    command.main(["--port", "/dev/fake", "--measure"])
    assert len(measured) == 1


def test_the_serial_port_passes_bytes_through(monkeypatch):
    import sys
    import types

    from ostinato.bench import SerialPort

    class Serial:
        def __init__(self, name, baud, timeout, write_timeout):
            self.opened, self.sent, self.closed = (name, baud), [], False

        def write(self, data):
            self.sent.append(data)

        def read(self, size):
            return b"R 1\n"

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=Serial))
    port = SerialPort("/dev/fake")
    port.write(b"D 0 0\n")
    assert port.read() == b"R 1\n"
    port.close()
    inner = port._serial
    assert inner.opened == ("/dev/fake", 115200) and inner.sent == [b"D 0 0\n"] and inner.closed
