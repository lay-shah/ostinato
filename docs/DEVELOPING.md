# Developing

Notes for working on the code, beside [CONTRIBUTING.md](../CONTRIBUTING.md).

- **Formatting:** run `ruff format` only on the files you change. Some older files are not formatted, and formatting whole folders fills a pull request with changes nobody made.
- **The motor board's tests** compile the board program on your computer, so they need a C++ compiler (`c++` or `g++`). Without one they are skipped, not failed.
- **Rover changes:** after changing how the rover plans, drives, or checks a room, run `python -m ostinato.robot --setup docs/room.example.json --check`. The example room must pass with no notes, and a test holds it to that. `pytest -k robot` runs the rover's end-to-end tests, including a set of made-up rooms.
- **Driving many rooms:** `python -m ostinato.rover_demo --random 80` drives the simulated rover round 80 made-up rooms in under a minute and counts how many the check refused, measured at every view, stopped short, or came too close. Run it before and after a change to the rover's planning or driving. On `main` at the time of writing, with the default seed: 13 refused, 61 measured everywhere, 6 stopped short, none unsafe. Its distance sensors see the room's furniture, as the rover's would. The stops are the open question in ROBOT.md's "Still unknown". Its wheels are simpler than the tests', which run the board's own code, so the counts differ a little from theirs.
- **The full test suite** takes about three minutes.
- **Where data goes:** trial files, run logs, rehearsal records, and room maps go in `data/`, which is never committed.
