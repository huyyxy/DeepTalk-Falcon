#!/bin/sh
set -eu
cd .validation
for file in s1.mp4 falcon.wav; do
  test -s "medium-$file" || curl -fsSL "https://oss.cslikai.cn/demos/medium/$file" -o "medium-$file"
done
ffmpeg -loglevel error -y -i s1.mp4 -i medium-s1.mp4 -i falcon.wav -i medium-falcon.wav -filter_complex "
[0:v]scale=360:640,drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='gte(t,4)*lt(t,6)'[l];
[1:v]scale=360:640[r];[l][r]hstack=inputs=2[v];
[2:a]volume=0:enable='gte(t,4)*lt(t,6)'[a];[a][3:a]amix=inputs=2:normalize=0[m]" -map '[v]' -map '[m]' -c:v libx264 -pix_fmt yuv420p -c:a pcm_s16le -t 10.24 pair.mkv
