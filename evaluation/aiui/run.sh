#!/bin/sh
# Run from the repository root. Keep the original dist and .validation/web intact.
set -eu
root=$PWD
out=$(mktemp -d "$root/.validation/aiui.XXXXXXXX")
echo "$out"
mkdir "$out/web" "$out/.validation"
ln -s "$root/weights" "$out/"
for f in pair.mkv falcon.wav medium-falcon.wav s1.mp4 medium-s1.mp4; do
  test -s "$root/.validation/$f"
  ln -s "$root/.validation/$f" "$out/.validation/"
done
for f in build.mjs serve.mjs visual.mjs native notices src test node_modules; do
  ln -s "$root/web/$f" "$out/web/"
done
.venv/bin/python tests/replay.py --compare --output "$out/replay.wav" > "$out/replay.txt"
cd "$out/web"
node build.mjs
export PORT=${PORT:-18873}
export FALCON_URL="http://127.0.0.1:$PORT/"
node serve.mjs &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
sleep 1
kill -0 "$server"
HOP=22 GUARD=3 node test/quality.mjs > ../quality.txt
sh "$root/evaluation/aiui/monitor.sh"
cd "$root"
node evaluation/aiui/fixed.mjs "$out"
sh evaluation/aiui/extra.sh "$out"
.venv/bin/python evaluation/aiui/score.py "$out"
.venv/bin/python evaluation/aiui/handoff/simulate.py > "$out/handoff.tsv"
.venv/bin/python evaluation/aiui/switch/observe.py "$out/switch.json"
# Optional read-only comparison against the adjacent project, with local models.
if [ -n "${ASD_DIR:-}" ]; then
  node evaluation/aiui/asd/compare.mjs "$ASD_DIR" > "$out/asd.json"
  for offset in 40 80; do
    node evaluation/aiui/asd/compare.mjs "$ASD_DIR" "$out/$offset" > "$out/$offset/asd.json"
  done
fi
