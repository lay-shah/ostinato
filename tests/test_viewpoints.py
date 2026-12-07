import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from ostinato.viewpoints import Observation, demo, load_pair, summarize


class ViewpointTests(unittest.TestCase):
    def test_reference_accounts_for_elapsed_time(self):
        row = Observation("front", 40, 17, 0.9, "ok", 10)
        self.assertEqual(row.reference_bpm, 15)

    def test_recovery_and_coverage_keep_declined_windows(self):
        first = Observation("near", 30, None, 0, "obstructed", 8)
        second = Observation("far", 30, 18, 0.9, "ok", 8)
        report = summarize([(first, second)])
        self.assertEqual(report["coverage"], 0.5)
        self.assertEqual(report["mean_absolute_error_bpm_on_reported"], 2)
        self.assertEqual(report["second_view_reports_after_first_decline"], 1)

    def test_no_accepted_reading_has_no_error_estimate(self):
        row = Observation("A", 30, None, 0, "weak", 7)
        self.assertIsNone(summarize([(row, row)])["mean_absolute_error_bpm_on_reported"])

    def test_simulation_includes_travel_observation_and_failure(self):
        runs = demo()["runs"]
        times = [run["time_to_reading_s"] for run in runs]
        self.assertEqual(times, [64, 34, 31, 31, 31, 67, None, None])
        self.assertEqual([run["spent_s"] for run in runs[-2:]], [64, 67])

    def test_simulated_results_rejected_by_webcam_report(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            path.write_text(json.dumps(demo()))
            with self.assertRaisesRegex(ValueError, "paired webcam"):
                load_pair(path)


def _trial(tmp_path, source="paired-webcam-v3", **change):
    rows = [
        {"view": "near", "elapsed_s": 30.0, "bpm": 14.0, "signal_quality": 0.8, "reason": "ok",
         "counted_breaths": 7, "trace": [[10.0, 14.0, 0.8, "ok"], [20.0, None, 0.0, "obstructed"]]},
        {"view": "far", "elapsed_s": 30.0, "bpm": None, "signal_quality": 0.0, "reason": "obstructed",
         "counted_breaths": 7, "trace": []},
    ]  # fmt: skip
    rows[0].update(change)
    path = tmp_path / "trial.json"
    path.write_text(json.dumps({"source": source, "observations": rows}))
    return path


def test_a_good_trial_file_loads_with_its_trace(tmp_path):
    near, far = load_pair(_trial(tmp_path))
    assert (near.view, far.view) == ("near", "far") and len(near.trace) == 2


def test_older_trial_files_load_without_a_trace(tmp_path):
    near, _ = load_pair(_trial(tmp_path, source="paired-webcam-v2"))
    assert near.trace == ()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"view": "far"}, "two distinct views"),
        ({"elapsed_s": 0.0}, "invalid observation"),
        ({"counted_breaths": 7.5}, "invalid observation"),
        ({"counted_breaths": -1}, "invalid observation"),
        ({"bpm": float("nan")}, "invalid observation"),
        ({"signal_quality": 1.5}, "invalid signal quality"),
        ({"trace": [[20.0, 14.0, 0.8, "ok"], [10.0, 14.0, 0.8, "ok"]]}, "replay trace"),  # out of order
        ({"trace": [[40.0, 14.0, 0.8, "ok"]]}, "replay trace"),  # after the trial ended
        ({"trace": [[10.0, 14.0, 2.0, "ok"]]}, "replay trace"),
        ({"trace": [[10.0, 14.0, 0.8, None]]}, "replay trace"),
    ],
)
def test_damaged_trial_files_are_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_pair(_trial(tmp_path, **change))


@pytest.mark.parametrize(
    "text, message",
    [
        ('{"source": "paired-webcam-v3", "observ', "damaged, or not a trial file"),
        ("[1, 2]", "expected a paired webcam trial"),
        ('{"source": "paired-webcam-v3"}', "invalid observation"),
        ('{"source": "paired-webcam-v3", "observations": [{"view": "near"}]}', "invalid observation"),
    ],
)
def test_unreadable_trial_files_are_named(tmp_path, text, message):
    path = tmp_path / "trial-7.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=message) as error:
        load_pair(path)
    assert "trial-7.json" in str(error.value)
