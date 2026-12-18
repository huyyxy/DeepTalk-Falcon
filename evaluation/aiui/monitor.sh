#!/bin/sh
# Run from the isolated web directory created by run.sh. Only change the selected button.
set -eu
unset DUAL SINGLE CUTS DURATION
for side in right left; do
  for cuts in continuous cuts; do
    for mode in normal dual; do
      if [ "$cuts" = cuts ]; then export CUTS=1; else unset CUTS; fi
      if [ "$mode" = dual ]; then export DUAL=1; else unset DUAL; fi
      if [ "$side" = left ]; then
        grep -q 'data-id="2"' test/monitor.mjs
        sed 's/data-id="2"/data-id="1"/' test/monitor.mjs | node --input-type=module
      else
        node test/monitor.mjs
      fi > "../$side-$cuts-$mode.json"
    done
  done
done
