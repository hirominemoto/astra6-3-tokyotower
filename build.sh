#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
g++ -Ofast -march=native -std=c++17 -fPIC -shared -o fx.so fx.cpp
python score.py
python foley.py
python film.py 0 25 picture.mp4
ffmpeg -nostdin -v error -y -i picture.mp4 -i sound.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 288k -ar 48000 -metadata title='塔のある町' -metadata artist='Astra6.3' -metadata comment='東京タワーと、ある夏の一日。音源素材　Versilian Studios VSCO 2 CE / VCSL (CC0)' -movflags +faststart Astra6.3_TokyoTower.mp4
