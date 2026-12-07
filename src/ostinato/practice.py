"""Practice counting breaths before a trial: `python -m ostinato.trial --practice`.

A drawn chest, seen from the side, breathes for 30 seconds at a rate the observer is not
told, a little unevenly as people do. The observer counts the breaths, types the count,
and is told the true one. A count within one breath of it is as good as counting gets
over 30 seconds. No camera is used and nothing is saved.
"""

import itertools
import math

import numpy as np

SECONDS = 30.0
FPS = 15
SIZE = (640, 360)


def breaths(rng, seconds=SECONDS):
    """When each breath in the window peaks, in seconds: 10 to 24 a minute, each interval
    up to 15% longer or shorter than the last."""
    rate = rng.uniform(10, 24)
    interval, t, peaks = 60 / rate, rng.uniform(0, 60 / rate), []
    while t < seconds:
        peaks.append(t)
        t += interval * rng.uniform(0.85, 1.15)
    return peaks


def rise(t, peaks):
    """How far the chest is risen at time t, 0 to 1: full at each peak, lowest halfway
    between two."""
    gap = peaks[1] - peaks[0] if len(peaks) > 1 else 4.0
    points = [peaks[0] - gap, *peaks, peaks[-1] + (peaks[-1] - peaks[-2] if len(peaks) > 1 else gap)]
    for a, b in itertools.pairwise(points):
        if a <= t <= b:
            return 0.5 + 0.5 * math.cos(2 * math.pi * (t - a) / (b - a))
    return 1.0


def frame(t, peaks):
    """A person lying on their back, seen from the side, at time t, as a BGR picture."""
    import cv2

    picture = np.full((SIZE[1], SIZE[0], 3), (52, 56, 58), np.uint8)
    picture[260:] = (70, 78, 84)
    cv2.line(picture, (0, 260), (SIZE[0], 260), (44, 48, 52), 3)
    lift = 10 * rise(t, peaks)  # px at the top of the chest
    chest = np.array([[170, 255], [190, 200 - lift], [330, 190 - lift], [420, 215 - lift / 2], [440, 255]])
    cv2.fillPoly(picture, [chest.astype(np.int32)], (112, 66, 34), cv2.LINE_AA)
    cv2.rectangle(picture, (440, 222), (600, 255), (62, 54, 48), -1)
    cv2.ellipse(picture, (120, 228), (52, 40), 0, 0, 360, (104, 140, 186), -1, cv2.LINE_AA)
    cv2.putText(picture, "Count the breaths", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
    cv2.putText(
        picture,
        f"{max(0.0, SECONDS - t):.0f} s",
        (560, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (220, 220, 220),
        2,
    )
    return picture


def score(counted, true, seconds=SECONDS):
    """A line saying how close a count was."""
    off = counted - true
    per_minute = abs(off) * 60 / seconds
    if off == 0:
        return f"Exactly right: {true} breaths."
    verdict = "as close as counting gets" if abs(off) <= 1 else "practice once more"
    return f"You counted {counted}; there were {true}. {abs(off)} {'more' if off > 0 else 'fewer'}, {per_minute:.0f} breaths/min off: {verdict}."


def habit(errors):
    """A hint when every count was off the same way, which practice can fix, or None."""
    if len(errors) < 2 or not all(errors) or len({e > 0 for e in errors}) > 1:
        return None
    if errors[0] > 0:
        return (
            "You counted more than there were every time. Count a breath only when the chest "
            "has risen and fallen again, and not one already under way when the time starts."
        )
    return (
        "You counted fewer than there were every time. Count each rise, even a small or "
        "quick one, and keep counting right up to the end."
    )


def run(rounds=3, show=None, ask=None, say=print, rng=None):
    """Some rounds of counting. `show(picture)` draws a frame and returns False to stop;
    `ask` defaults to input, looked up when called. Returns the counts' errors, in breaths."""
    ask = ask or input
    rng = rng or np.random.default_rng()
    errors = []
    for i in range(1, rounds + 1):
        say(f"Round {i} of {rounds}: count every breath you see for {SECONDS:.0f} seconds.")
        ask("Press Enter to start. ")
        peaks = breaths(rng)
        for k in range(int(SECONDS * FPS)):
            if show is not None and show(frame(k / FPS, peaks)) is False:
                return errors
        while True:
            answer = ask("How many breaths? ").strip()
            if answer.isdigit():
                break
            say("Type the number of breaths you counted.")
        errors.append(int(answer) - len(peaks))
        say(score(int(answer), len(peaks)))
    within = sum(abs(e) <= 1 for e in errors)
    say(f"Within one breath in {within} of {len(errors)} rounds.")
    if hint := habit(errors):
        say(hint)
    return errors
