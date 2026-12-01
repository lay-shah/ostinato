import itertools

import numpy as np
import pytest

from ostinato import practice, trial


def test_breaths_come_at_a_believable_rate():
    for seed in range(20):
        peaks = practice.breaths(np.random.default_rng(seed))
        assert 4 <= len(peaks) <= 13  # 10 to 24 a minute, over 30 s
        assert all(0 <= t < practice.SECONDS for t in peaks)
        assert all(b > a for a, b in itertools.pairwise(peaks))


def test_the_chest_is_full_at_each_peak_and_low_between():
    peaks = [2.0, 6.0, 10.0]
    assert practice.rise(6.0, peaks) == pytest.approx(1.0)
    assert practice.rise(8.0, peaks) == pytest.approx(0.0)
    assert 0 <= practice.rise(0.0, peaks) <= 1 and 0 <= practice.rise(29.0, peaks) <= 1
    full, low = practice.frame(6.0, peaks), practice.frame(8.0, peaks)
    assert full.shape == (360, 640, 3) and (full != low).any()


def test_scores():
    assert practice.score(8, 8) == "Exactly right: 8 breaths."
    assert "as close as counting gets" in practice.score(9, 8)
    assert "3 fewer, 6 breaths/min off: practice once more" in practice.score(5, 8)


def test_rounds_of_counting():
    said, answers, shown = [], iter(["", "lots", "7", "", "100"]), []
    errors = practice.run(rounds=2, show=shown.append, ask=lambda q: next(answers), say=said.append,
                          rng=np.random.default_rng(3))  # fmt: skip
    assert len(errors) == 2 and len(shown) == 2 * practice.SECONDS * practice.FPS
    assert "Type the number of breaths you counted." in said
    assert said[-1].startswith("Within one breath in")
    # Stopping the window stops the practice.
    assert practice.run(rounds=2, show=lambda p: False, ask=lambda q: "", say=said.append) == []


def test_trial_command_runs_practice(monkeypatch):
    import cv2

    ran = []
    monkeypatch.setattr(practice, "run", lambda show: ran.append(show))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    trial.main(["--practice"])
    assert ran
