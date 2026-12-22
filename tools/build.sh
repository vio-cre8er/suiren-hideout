#!/bin/sh
# assets/ を最初から作り直す（Linux か WSL 用）。
# 必要なもの：gcc, python3 (numpy scipy pillow), node, Noto Serif CJK
set -e
cd "$(dirname "$0")"
[ -d node_modules ] || npm install --no-audit --no-fund
rm -rf work && mkdir work && cd work
ln -s ../node_modules node_modules; cp ../lod.mjs ../package.json .
C="gcc -O3 -march=native -ffast-math -fopenmp"
$C ../bake.c -o bake -lm; $C ../valley.c -o valley -lm
echo "1/6 洞窟の形"; ./bake > meta0.json
echo "2/6 小物"; python3 ../props.py
echo "3/6 光の焼き込み"; ./bake > meta.json; WALK=1 ./bake
echo "4/6 軽い形"; python3 ../lod.py
echo "5/6 まとめ"; python3 ../pack.py
echo "6/6 質感と遠景"; for t in rock props water; do python3 ../tex_$t.py; done
./valley > valley.raw; python3 -c "import numpy as np;from PIL import Image;Image.fromarray(np.fromfile('valley.raw','u1').reshape(1024,4096,4)).save('night.webp',quality=84,method=6)"
cp *.webp ../../assets/
echo 完了
