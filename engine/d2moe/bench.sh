#!/bin/bash
# Timing sweep for blockffn: FFN of the Muse size (6656 x 19968), in RAM and streamed from disk (O_DIRECT).
#   ./bench.sh WORKDIR  (needs ~7 GB of disk)  -> WORKDIR/bench.jsonl
set -e
export OMP_WAIT_POLICY=passive   # no busy-waiting: keeps timings stable
src=$(cd "$(dirname "$0")" && pwd); mkdir -p "$1"; cd "$1"
g++ -O3 -march=native -fopenmp "$src/blockffn.cpp" -o blockffn
: > bench.jsonl
for bs in 256 64 832; do
  ./blockffn gen layers$bs.bin --block $bs --layers 4
  run() { ./blockffn run layers$bs.bin --block $bs --layers 4 "$@" | tee -a bench.jsonl; }
  run --router none --tokens 12
  for a in 0.78 0.6 0.45; do run --router energy --rank 256 --active $a --tokens 12; done
  if [ $bs = 256 ]; then
    run --router energy --rank 512 --active 0.6 --tokens 12
    run --router sketch --rank 256 --active 0.6 --tokens 12
    for a in 0.78 0.6; do run --router sketch --rank 1024 --active $a --tokens 12; done
    run --router none --tokens 6 --direct
    for a in 0.78 0.6 0.45; do run --router energy --rank 256 --active $a --tokens 6 --direct; done
    run --router sketch --rank 1024 --active 0.6 --tokens 6 --direct
  fi
  rm layers$bs.bin
done
