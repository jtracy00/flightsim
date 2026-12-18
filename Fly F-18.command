#!/bin/zsh
# Double-click to fly: starts the sim's local server if it isn't running, then opens an F/A-18 flight in Chrome.
#   Region and start can be changed below (start: runway, air or approach). Close this window to stop the server
#   (if this window started it).
REGION=pax
START=runway

cd "$(dirname "$0")"
URL="http://localhost:5173/?region=$REGION&fly=$START"

started=""
if ! lsof -nP -iTCP:5173 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Starting the sim server…"
  npm run dev -- --port 5173 --strictPort > cache/launcher.log 2>&1 &
  started=$!
  for i in {1..60}; do
    curl -s -o /dev/null http://localhost:5173/ && break
    # a dev server for this project already runs on another port: use that one
    other=$(grep -o 'another Vite dev process for this project at http://localhost:[0-9]*' cache/launcher.log 2>/dev/null | grep -o '[0-9]*$')
    if [ -n "$other" ]; then URL="http://localhost:$other/?region=$REGION&fly=$START"; started=""; break; fi
    sleep 0.5
  done
fi

if [ -d "/Applications/Google Chrome.app" ]; then
  open -a "Google Chrome" "$URL"          # WebGPU
else
  open -a Safari "$URL"
fi
echo "Flying from $START at $REGION: $URL"

if [ -n "$started" ]; then
  echo "The sim server runs while this window is open. Close it (or press Ctrl-C) to stop."
  trap 'kill $started 2>/dev/null; exit 0' INT TERM HUP
  wait $started
else
  echo "The sim server was already running; this window can be closed."
  sleep 3
fi
