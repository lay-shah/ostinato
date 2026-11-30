#!/bin/bash
# Double-click in Finder. Drives a simulated rover, in the drawn room or in yours.
cd "$(dirname "$0")/.." || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Set up Ostinato first. See README.md."
  read -r -p "Press Enter to close. "
  exit 1
fi
echo "Drag a room's setup file into this window and press Enter,"
read -r -p "or just press Enter for the drawn room: " room
room="${room%"${room##*[![:space:]]}"}"  # Finder adds a space after a dragged file
room="${room//\\ / }"                    # and a backslash before each space in its name
if [ -n "$room" ]; then
  .venv/bin/python -m ostinato.rover_demo --setup "$room" || read -r -p "Press Enter to close. "
else
  .venv/bin/python -m ostinato.rover_demo || read -r -p "Press Enter to close. "
fi
