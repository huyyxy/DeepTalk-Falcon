#!/bin/sh
# Two disjoint time slices of the same speakers. Same cuts, grid and labels.
set -eu
for offset in 40 80; do
  dir=$1/$offset
  mkdir "$dir"
  for f in falcon medium-falcon; do
    ffmpeg -nostdin -v error -ss "$offset" -i ".validation/$f.wav" -t 10.24 \
      -c:a pcm_f32le "$dir/$f.wav"
  done
  ffmpeg -nostdin -v error -ss "$offset" -i .validation/s1.mp4 \
    -ss "$offset" -i .validation/medium-s1.mp4 \
    -i "$dir/falcon.wav" -i "$dir/medium-falcon.wav" -filter_complex "
    [0:v]scale=360:640,drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='gte(t,4)*lt(t,6)'[l];
    [1:v]scale=360:640[r];[l][r]hstack=inputs=2[v];
    [2:a]volume=0:enable='gte(t,4)*lt(t,6)'[a];[a][3:a]amix=inputs=2:normalize=0[m]" \
    -map '[v]' -map '[m]' -c:v libx264 -pix_fmt yuv420p -c:a pcm_s16le -t 10.24 "$dir/pair.mkv"
  node evaluation/aiui/fixed.mjs "$dir" "$dir"
done
