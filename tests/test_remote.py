import socket
import time
from pathlib import Path

import pytest

from ostinato import remote
from ostinato.remote import Listener, Remote, load_key, make_key, opened, sign
from ostinato.rover import STOP, Drive, Guard

KEY = bytes(range(32))


@pytest.fixture
def pair():
    listener = Listener(KEY, port=0, host="127.0.0.1")
    r = Remote(KEY, "127.0.0.1", port=listener.port)
    yield listener, r
    listener.close()
    r.close()


def settle(listener, r, guard, t, go, steps=3):
    """Exchange a few messages, as about 0.3 s would."""
    r.go = go
    for _ in range(steps):
        r.step(t)
        t += 0.1
        time.sleep(0.01)  # let the message arrive
        listener.poll(t, guard, "status here")
        time.sleep(0.01)
    r.step(t)  # read the last answer
    return t


def allowed(guard, t):
    guard.sensors(t, 5, 5)
    guard.person(t, 3, False)
    guard.allow(t, Drive(0.1, 0))
    return guard.allow(t + 0.05, Drive(0.1, 0)) != STOP


def test_go_and_stop(pair):
    listener, r = pair
    guard = Guard()
    guard.emergency_stop()
    t = settle(listener, r, guard, 0.0, go=False)
    assert r.connected(t) and r.status == "status here" and not allowed(guard, t)
    t = settle(listener, r, guard, t, go=True)
    assert listener.go and allowed(guard, t)
    t = settle(listener, r, guard, t, go=False)
    assert guard.stopped and not allowed(guard, t)


def test_silence_stops_it(pair):
    listener, r = pair
    guard = Guard()
    t = settle(listener, r, guard, 0.0, go=True)
    assert allowed(guard, t)
    time.sleep(0.01)
    listener.poll(t, guard)  # the last heartbeat sent
    t += 0.6
    listener.poll(t, guard)
    assert not allowed(guard, t) and guard.reason == "no news from link"


def test_ignores_unsigned_wrong_key_and_replayed(pair):
    listener, r = pair
    guard = Guard()
    t = settle(listener, r, guard, 0.0, go=True)
    nonce = r.nonce
    t = settle(listener, r, guard, t, go=False)
    assert guard.stopped
    sneaky = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = ("127.0.0.1", listener.port)
    for data in (
        f"H,{nonce},999,1".encode(),
        sign(bytes(32), f"H,{nonce},999,1"),
        sign(KEY, f"H,{nonce},1,1"),  # an old count
        sign(KEY, "H,0000000000000000,999,1"),  # a number it never gave out
        sign(KEY, f"H,{nonce},x,1"),
        b"\xff" * 600,
    ):
        sneaky.sendto(data, target)
        time.sleep(0.01)
        t += 0.05
        listener.poll(t, guard)
    sneaky.close()
    assert guard.stopped and not listener.go


def test_a_restarted_remote_is_heard_again(pair):
    listener, first = pair
    guard = Guard()
    t = settle(listener, first, guard, 0.0, go=True)
    second = Remote(KEY, "127.0.0.1", port=listener.port)
    try:
        for _ in range(30):
            t = settle(listener, second, guard, t, go=False, steps=1)
        assert guard.stopped
    finally:
        second.close()


def test_signing():
    body = "H,ab,1,1"
    assert opened(KEY, sign(KEY, body)) == body
    assert opened(KEY, sign(KEY, body).replace(b"1|", b"0|")) is None
    assert opened(bytes(32), sign(KEY, body)) is None
    assert opened(KEY, b"no bar") is None


def test_key_files(tmp_path):
    path = make_key(tmp_path / "key.txt")
    assert len(load_key(path)) == 32 and (path.stat().st_mode & 0o777) == 0o600
    with pytest.raises(FileExistsError):
        make_key(path)
    (tmp_path / "bad.txt").write_text("1234")
    with pytest.raises(ValueError):
        load_key(tmp_path / "bad.txt")
    remote.main(["--make-key", str(tmp_path / "other.txt")])
    with pytest.raises(SystemExit):
        remote.main(["--robot", "127.0.0.1"])


def test_the_remote_learns_where_the_rover_thinks_it_is(pair):
    listener, r = pair
    guard, t = Guard(), 0.0
    for _ in range(3):
        r.step(t)
        t += 0.1
        time.sleep(0.01)
        listener.poll(t, guard, "@1.20 -0.50 3.14 0.06;driving; ok")
        time.sleep(0.01)
    r.step(t)
    assert r.pose == (1.2, -0.5, 3.14, 0.06) and r.status == "driving; ok"


def test_split_pose():
    from ostinato.remote import split_pose

    assert split_pose("@1 2 3 0.1;rest") == ((1.0, 2.0, 3.0, 0.1), "rest")
    for plain in ("no answer yet", "@1 2;rest", "@a b c d;rest", "@1 2 3 nan;rest", "@1 2 3 4"):
        assert split_pose(plain) == (None, plain)


def test_the_map_shows_the_rover(tmp_path):
    from pathlib import Path

    from ostinato.remote import map_view
    from ostinato.setup_file import Setup

    setup = Setup.load(Path(__file__).parent.parent / "docs" / "room.example.json")
    empty, there = map_view(setup, None), map_view(setup, (2.4, 0.3, 3.14, 0.05))
    assert empty.shape == there.shape and empty.shape[1] == 420
    assert (there != empty).any()
    green = (there == (120, 210, 120)).all(axis=2)
    assert green.any() and not (empty == (120, 210, 120)).all(axis=2).any()


def test_the_rover_tells_the_remote_where_it_is(tmp_path):
    from ostinato.remote import split_pose
    from ostinato.robot import Robot, Setup

    setup = Setup.load(__import__("pathlib").Path(__file__).parent.parent / "docs" / "room.example.json")

    class Quiet:
        def write(self, data):
            pass

        def read(self):
            return b""

    pose, rest = split_pose(Robot(setup, Quiet()).remote_status())
    assert pose[:2] == (2.4, 0.3) and rest.startswith("driving")


@pytest.mark.parametrize("leave", ["q", "close", "ctrl-c"])
def test_the_remote_window_sends_go_and_always_stop_on_leaving(tmp_path, monkeypatch, leave):
    import cv2

    sent = []

    class Recording(Remote):
        def step(self, now):
            sent.append(self.go)
            super().step(now)

    keys = iter([ord("g"), -1, ord(" "), ord("g"), -1])
    visible = [1.0]

    def wait_key(ms):
        try:
            return next(keys)
        except StopIteration:
            if leave == "ctrl-c":
                raise KeyboardInterrupt from None
            if leave == "close":
                visible[0] = 0.0
                return -1
            return ord("q")

    monkeypatch.setattr(remote, "Remote", Recording)
    monkeypatch.setattr(cv2, "imshow", lambda title, screen: None)
    monkeypatch.setattr(cv2, "waitKey", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda title, prop: visible[0])
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    key = make_key(tmp_path / "remote.key")
    room = tmp_path / "room.json"
    room.write_text((Path(__file__).parents[1] / "docs" / "room.example.json").read_text())
    remote.main(["--robot", "127.0.0.1", "--key", str(key), "--setup", str(room)])
    # g sends go, space stops it, g again; then, however the operator leaves, three stops.
    assert sent[:5] == [False, True, True, False, True]
    assert True in sent[5:-3] and sent[-3:] == [False, False, False]


def test_a_key_file_that_is_not_hex_is_refused(tmp_path):
    (tmp_path / "key.txt").write_text("zz" * 32)
    with pytest.raises(ValueError, match="64 hex digits"):
        load_key(tmp_path / "key.txt")


def test_making_a_key_over_an_existing_file_stops(tmp_path):
    path = make_key(tmp_path / "key.txt")
    before = path.read_text()
    with pytest.raises(SystemExit) as stopped:
        remote.main(["--make-key", str(path)])
    assert stopped.value.code == 1 and path.read_text() == before  # never overwritten


def test_the_remote_ignores_signed_answers_from_another_port(pair):
    # Only the rover's port may answer, even with the right key.
    _, r = pair
    stranger = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    stranger.bind(("127.0.0.1", 0))
    try:
        r.step(0.0)  # so the remote has an address to answer
        address = r.sock.getsockname()
        stranger.sendto(sign(KEY, "S,abc,all fine"), ("127.0.0.1", address[1]))
        time.sleep(0.02)
        r.step(0.1)
        assert not r.connected(0.1) and r.status == "no answer yet"
    finally:
        stranger.close()
