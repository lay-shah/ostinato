# Contributing

1. Pick or open an issue and assign it to yourself.
2. Branch from `main`, for example `feature/breathing-filter`.
3. Add or update tests, then run `pytest` and `ruff check .`.
4. Open a pull request and have another teammate review it.

Never commit secrets, participant video, or identifiable health data. Trial files, run logs, and rehearsal records go in `data/`, which is never committed.

## Things that are easy to miss

- **The browser version** runs a bundle of the Python core. After changing `breathing.py`, `chest.py`, `decision.py`, `response.py`, or `app.py`, rebuild it with `python docs/build_web_core.py` and commit `docs/live-core.json` too.
- **Formatting:** run `ruff format` only on the files you change. Some older files are not formatted, and formatting whole folders fills a pull request with changes nobody made.
- **The motor board's tests** compile the board program on your computer, so they need a C++ compiler (`c++` or `g++`). Without one they are skipped, not failed.
- **Rover changes:** after changing how the rover plans, drives, or checks a room, run `python -m ostinato.robot --setup docs/room.example.json --check`; the example room must pass with no notes, and a test holds it to that.
- **The full test suite** takes about three minutes. `pytest -k robot` runs just the rover's end-to-end tests.
