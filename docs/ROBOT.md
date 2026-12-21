# Robot build plan

A new rover that drives to one person, **stops**, and measures from a camera on a mast. Nothing here has been built, and none of the software has run on hardware. Prices are rough, from November 2026 listings or estimates; check them before buying.

## Build in this order

| Step | Done when | Tool | Cost |
|---|---|---|---|
| 1. Camera position | Counted-breath trials on people lying down, at several heights and distances, show where a rate is given and how far off it is | `python -m ostinato.trial` | $0 |
| 2. Room | The setup check passes, its map matches the room, and a webcam standing at each view sees the markers within about 5% and the person within 0.25 m | `python -m ostinato.robot --check --map`, then `--rehearse` | $0 |
| 3. Computer | The speed test's rover line gives 10 frames/s or more, with a photo of a person | `python -m ostinato.speed --image photo.jpg` | borrow first |
| 4. Chassis | Wheels far enough apart not to tip, with the real part weights | `python -m ostinato.tipping --part …` | $90-200 |
| 5. Mast | The camera is steady within 2 s of every push | `python -m ostinato.shake` | $30-50 |
| 6. Wiring | Every check passes with the wheels off the ground | [WIRING.md](WIRING.md), `python -m ostinato.bench` | $140-220 |
| 7. Driven by hand | Stops 1 m away, measures, moves to a second view, with the remote | `python -m ostinato.remote` | $0 |
| 8. Autonomy | Goes between marked viewpoints by itself and stops for obstacles | `python -m ostinato.robot` | $0-50 |

Do not buy the rover before steps 1 and 2 work. Neither needs more than a laptop and a webcam.

## Where to put the camera

`python -m ostinato.placement` calculates which side views are worth trying, assuming a 5 mm chest rise and a 70 degree camera.

| Lens height | Distance along the ground | Angle | Chest motion |
|---|---|---:|---:|
| 0.6 m | 0.8-1.25 m | 18-27 degrees | 1.7-2.3 px |
| **0.8 m** | **0.8-1.5 m** | **22-37 degrees** | **1.3-1.8 px** |
| 1.0 m | 1.0-1.5 m | 28-39 degrees | 1.2-1.4 px |

Start with a 0.8 m mast. It leaves the widest range of distances, and a 1 m gap keeps the rover clear of the person. Lower, the shoulders overlap. Higher, the chest mostly moves toward the camera and a raised hand may be missed. Keep the camera level from side to side: only motion up and down the image is measured.

These are calculations. Real chest motion varies by person, clothing, and position, and can be smaller than 5 mm.

## Parts

| Part | Requirement | Rough cost |
|---|---|---:|
| Computer | 10 frames/s on the speed test's rover line; Raspberry Pi 5 8 GB is a candidate, not yet tested | $175-200 |
| Chassis | Four wheels, encoders, about 3 kg payload; about 27 cm wide and long for a 0.8 m mast | $90-200 |
| Motor board, driver, distance sensors | Arduino-compatible board, PWM and direction driver, two HC-SR04 | $30-50 |
| Camera | 70 degrees across, 720p, fixed focus | $25-40 |
| Mast and pan-tilt | Stiff tube; 3D-printed mounts | $30-50 |
| Speaker | Heard at 2 m | $10-15 |
| Power | Battery with protection, fuses, separate supplies for motors and computer, two-pole emergency stop | $70-110 |
| Storage, cooling, wiring | | $40-60 |

About $470-725 in total. The 27 cm comes from `python -m ostinato.tipping` with guessed masses: a sudden stop going down a 10 degree slope decides it. Weigh the parts and run it again before choosing a chassis, and keep the battery low.

## Safety rules

- A person holds the emergency stop whenever the motors have power.
- Slower than 0.3 m/s near people, and 0.2 m/s backwards. Keep the rover's middle at least 1 m from every part of them, head and feet included; with a 27 cm chassis its nearest edge is then about 0.85 m away. Never drive over or behind someone.
- Motors stop if the computer, remote, or a sensor goes quiet for 0.5 s.
- Never measure while moving. After stopping, it waits until the picture itself has been still for 2 s, not just the wheels. If it never steadies within 10 s, it tries the next view. A blank wall cannot be followed, so there it only waits 2 s.
- Check that it does not tip on a 10 degree slope or when stopping suddenly, with the mast on.
- Use healthy adults who agree to take part. This is not a medical device.

## How it stays safe

Each layer stops the wheels on its own, so one failing does not move the rover.

1. **Emergency stop switch.** One pole cuts motor power directly. The other tells the board, wired so that a cut wire reads as pressed. See [WIRING.md](WIRING.md).
2. **Motor board** (`firmware/ostinato_board`). Stops after 0.5 s without a good command, ignores damaged or repeated commands, waits for a stop command after any halt, cuts off a wheel that is pushed but does not turn for a second, and stops for good, until it is restarted, when the battery stays below its own cutoff for a second, even with the computer gone. Wheel speeds above 450 mm/s are refused.
3. **Guard** (`ostinato.rover`). Every command passes through it. It limits speed (0.2 m/s backwards) and acceleration, keeps its middle 1 m from the person (from the whole body when the setup file says which way they lie), stops for obstacles, and stops when the remote, a sensor, the position estimate, or its own loop goes quiet for 0.5 s. Turning on the spot is the only movement allowed without knowing how far away the person is. An emergency stop holds until the operator clears it.
4. **Position** (`ostinato.localize`). When it is unsure where it is, it says nothing to the guard, so the rover stops. It may first turn once around in place to find a marker. Once it starts, it keeps turning until it is well within the limit (12 cm) or has gone once round: stopping as soon as it was just within the limit left it turning a little at a time, for minutes, in some rooms.
5. **Person check.** With the camera's height in the setup file, it stops if the person is more than 0.25 m from where the file says, or was not seen in place before it leaves a viewpoint. With the head direction too, it stops if their shoulders and hips show them lying more than 45 degrees from it, head and feet swapped included.
6. **Battery.** With `battery_low` in the setup file, the rover holds its wheels and asks for a person once the battery has stayed below it for about 2 s, so a short dip when starting off passes.
7. **Remote** (`ostinato.remote`). Signed heartbeats, 10 a second. Old ones played back are ignored.

## Software

| Command | What it does |
|---|---|
| `python -m ostinato.localize --print 1 2 3 4` | Markers to print and tape upright around the room |
| `python -m ostinato.marker_range`, also `--blur 2 --light 0.3 --noise 10` | How far a drawn marker is read, sharp or blurred, lit or dim, and how far off |
| `python -m ostinato.calibrate --print`, then `--square 25` | Measures the camera's lens with a printed board |
| `python -m ostinato.bench --port …` | First power-on checks, wheels off the ground; `--measure` finds counts per meter |
| `python -m ostinato.robot --setup room.json --check`, with `--map room.png` to draw it | Checks a setup file: start too near the person, a viewpoint with no marker in view or one turned away, a marker on the path, furniture in the way or hiding a marker, long stretches of the way with no marker in view |
| `python -m ostinato.robot --setup room.json --rehearse all`, or double-click `launch/Rover Rehearsal.command` | No board needed: stand a webcam at the start and then each view, pressing N to move on, and compare what it sees, markers, the person, and which way they lie, with the setup file, once a second, the person from the middle of that second's pictures, so one bad guess by the pose model does not show. A summary for every place ends it. `--rehearse 1` does one view, 0 the start |
| `python -m ostinato.remote --make-key key.txt` | Makes the key shared by the remote and the rover |
| `python -m ostinato.robot --setup room.json --port … --key key.txt` | Runs the rover. It refuses a setup file the check finds problems in, and starts stopped. Before leaving each view it asks the person aloud to raise a hand, unless `--no-prompt` |
| `python -m ostinato.remote --robot <address> --key key.txt` | The operator's window: G lets it move, Space stops it. Add `--setup room.json` to see on the room's map where the rover thinks it is, and how sure |
| `… --log data/run.jsonl`, then `--replay data/run.jsonl` | Saves and summarizes a run, without pictures; add `--map run.png` to draw the way it went on the room |
| `python -m ostinato.rover_demo`, or `--setup room.json` for your own room | The whole thing on a drawn person and room, or in the room a setup file describes, furniture included; also `launch/Rover Simulation.command` |

The setup file holds a person's measurements: where the rover starts, where the person is and which way they lie, the markers and which way they face, known furniture, the viewpoints, the camera, and the battery's low voltage. Start from [room.example.json](room.example.json), which passes the check, and replace every number with one measured in the room, as [MEASURING.md](MEASURING.md) explains. The format is explained at the top of `src/ostinato/setup_file.py`. Run logs hold the breathing result, so keep them in `data/`, which is never committed. Without `--key`, the rover takes G and Space from its own window, which is only for testing on a stand. Notes for changing the rover's code, and its tests, are in [DEVELOPING.md](DEVELOPING.md).

## Knowing where it is

It combines the wheel encoders with the printed markers, which the measuring camera also sees, and keeps track of how sure it is. It looks for markers in every picture while it may move, and twice a second while stopped. The camera looks to the rover's left, so it goes round the person counter-clockwise forwards and clockwise backwards, keeping the camera on the person and the markers beyond them. Mounted on the right (`"pan": -90` in the setup file), it does the opposite. The check notes long stretches of the way with no marker in view. Stopped, nothing changes but the noise, and the time is better spent measuring. Turn each marker to face the viewpoints that use it, and put the direction it faces in the setup file as `[x, y, facing]`: turned 50 degrees or more away, a blurred camera reads it reliably only to about 3 m. With facings, the setup check counts a marker turned more than 45 degrees from a view only within 3 m, and one turned more than 65 degrees not at all. A person still has to place it at the start and measure where the casualty is, which way they lie, and where the markers are: it does not find people by itself.

## Tested so far, in simulation only

Simulated wheels, sightings, and boards are kinder than real ones. Each result is from drives against the board's own compiled code unless it says otherwise.

**Getting there and keeping clear**

- 300 of 300 drives reached the first viewpoint, with up to 30% of messages lost or damaged, and none came nearer than 1.24 m to the person (rerun after the changes below).
- Everything at once, in the example room with the person lying down and furniture on the short way to view 1: 8 of 8 drives measured at both views, with and without 20% of messages lost, never nearer than 1.26 m to the person or 1.17 m to the furniture. This found three problems, now fixed: going round at 1.25 m, the guard's margin for uncertainty held the rover still near the feet, so it goes round at 1.5 m and comes in to 1.25 m at each view; the long way round needed more than the 90 s a leg was allowed; and going round clockwise, the camera faced the walls, so it drives that way backwards.
- 80 made-up rooms, with the person lying any way, markers on the walls, up to four pieces of furniture, the camera on either side, views chosen automatically, and 30% of messages lost: all 70 the check accepted measured at every view, never within 1 m of the person or touching furniture. The other 10 were refused, furniture blocking the way round. Trying such rooms found three problems, now fixed: suggested views reachable only through furniture or with long stretches out of sight of markers, a camera on the right turned away from the person, and legs timing out while turning to look for markers.
- Around a person lying down, with views on both sides: told which way the head is, it came no nearer than 1.24 m to any part of them in 20 drives. Told only where the chest is, it passed 0.15 m from the feet. Give the head direction.
- With a box on the short way round to a viewpoint, it stopped for it, turned back, and reached the view the other way round, in 5 of 5 drives (plain simulation). It tries the other way once per view, then moves on. It does not take the other way if that passes furniture the setup file lists, at any width it could go round; it moves on instead.
- Reversing round clockwise into a box the setup file does not list, the rear sensor stopped it, and it went the other way forwards: 3 of 3 drives, at least 0.3 m short of the box.
- 240 made-up rooms (`python -m ostinato.rover_demo --random 80`, seeds 7, 1 and 2), with the distance sensors seeing the furniture: measured at every view in 168, against 154 before a search was made to finish once started; 21 stopped short, against 35; none unsafe either way. With sensors that saw nothing, the old way of going round the other side took the rover through listed furniture in 3 rooms. Planning the way round clear of where the distance sensors would stop it for listed furniture, not only 0.35 m from it, then made it 174 and 15; of those 15, 13 stopped unsure of its position. Of the other two, one stopped 9 cm short of a viewpoint: unsure by 15 cm, the guard kept it 1 m plus 30 cm from the person, and it gave the view up as blocked. Held within 15 cm of a viewpoint for 2 s, it now measures from there, a little further from the person. That room now measures at both views; another, whose first view this let it reach sooner, then stopped unsure on the way to its second, so the totals stay 174 and 15, now 14 of them unsure. In the last, a few centimeters off its first view, every way round to the second came near enough a table for the distance sensors to stop it, by the 0.1 m kept for turning; it took the first way clear of the table, and they stopped it 0.26 m short. With no way clear of the sensors, it now takes the one that keeps them furthest from furniture: 175 and 14, all 14 unsure of its position.

**Stopping when something is wrong**

- With no marker in sight, it turned once and stopped. After a cut cable, an emergency stop, or a board restart, the wheels never turned again.
- The person check caught every shift of 0.28 m or more, with no false alarms in 30 drives. With the chest scattered by 30 pixels and 4 sightings in 10 placed anywhere in the picture, as a rough pose model might, it still measured without a false stop, and still stopped for a person 0.4 m from where the file says: it judges only the largest group of the last 15 sightings that agree, and only once that is most of them. It takes the middle of the chest to be a quarter of the way from the shoulders to the hips. Halfway, as it first did, is near the navel: about 0.12 m toward the feet for an adult, half the 0.25 m allowed.
- Seeing shoulders and hips through the camera, it stopped in 10 of 10 drives when the person lay 55 degrees or more from the setup file, head and feet swapped included, and in none up to 35 degrees. With the shoulders and hips scattered by 20 pixels and 3 in 10 placed anywhere in the picture, it went on without stopping in 6 of 6 drives with the person up to 20 degrees from the file and in 3 of 3 at 35 degrees, and stopped in 6 of 6 at 55 degrees or more. Averaging all 15 sightings, as it first did, those wild guesses stopped it in 4 of 6 drives around a person lying exactly as the file says.
- With the picture shaking for 4 s after it stopped, it held still and began measuring 2 s after the shaking ended. The steadiness check settled on a still, grainy picture and waited out a simulated 10 px wobble.
- The board program, on simulated motors 15% weaker than it assumes, held speed within 5% and stopped within about 0.5 s of silence. It cut the motors about a second after the battery fell below its cutoff, and did not start them again when the voltage recovered.

**Reading markers** (drawn pictures, not drives)

- 16 cm markers, read by a 720p 70 degree camera: facing it, reliably to 6 m when sharp and 5 m when blurred (2 px), with distances off by 1-3% and directions by about 0.001 rad. That is inside what the position estimate assumes (4% and 0.02 rad) to about 4 m. Turned 50 degrees away and blurred, only to about 3 m, and blurred in a dim room, 2 m. Without facings in the setup file, the check counts every marker within 4.9 m as seen, whichever way it faces.

## Still unknown

- Breathing accuracy on people, seated or lying down
- Whether blankets, thick clothing, or injuries hide chest motion
- Frame rate on the robot's computer. On an Apple M4 laptop, finding markers nearly doubles the time for each picture, so a computer that runs the desktop app well may still be too slow for the rover
- How long the mast shakes after stopping
- Whether one marker is enough on the way round. A single marker 3 m away fixes the rover's distance and direction to it but not, together, its heading and sideways position: about 3 degrees of heading doubt is 0.15 m sideways, the limit it drives with. In about 5 of 80 made-up rooms the rover still stops, unsure, rather than driving on. Long stretches with one marker or none in view did not predict which: rooms that worked had longer ones. None of these helped: choosing views to avoid such stretches, driving with more doubt, needing to be surer to drive again, turning first toward where markers should be, or creeping on slowly while a little unsure. Turning once round on the spot to look for markers itself adds about 14 degrees of heading doubt, so the search can leave it less sure than before. No way of moving can settle it while that one marker is the only one in view: turning the rover's whole path, and its heading, about the marker changes neither what the marker looks like from each place nor what the wheels count, so the doubt can only come back down from a second marker, or from a fix it already had. That is why none of the above helped. A second marker in view on the way round is the cure, and more markers are the way to get one: in 240 made-up rooms the rover stopped short in 1 in 5 rooms with three markers and 1 in 36 with six or seven, and the setup check notes rooms with fewer than five. One more marker, placed at random on the walls, fixed 30 of 45 tries in rooms where it had stopped; placed where the route saw fewest, 11 of 15, little better, so where it goes matters less than that it is there.
- How well markers are read, and the person is found, by a real camera in a real room. `--rehearse` answers this with a laptop, before anything is built
