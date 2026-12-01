#!/usr/bin/env bash
# Experimento 1: sensibilidade a largura de banda em hardware real (WSL2, i7-7700).
# Roda cada workload com k = 0..3 instancias de STREAM "intrusas" competindo pela DRAM.
# Saida: exp1.csv (workload,k,rep,time)  -> tempo em segundos (menor = melhor)
# Uso:  bash exp1.sh            (completo, ~30-40 min)
#       QUICK=1 bash exp1.sh    (teste rapido, ~8 min)
set -eo pipefail
cd "$(dirname "$0")"

REPS=${REPS:-5}; G=${G:-21}; N=50000000
if [ "${QUICK:-0}" = "1" ]; then REPS=2; G=20; fi

echo "== Dependencias =="
if ! command -v gcc >/dev/null || ! command -v git >/dev/null; then
  sudo apt-get update && sudo apt-get install -y build-essential git wget python3-pip
fi
pip3 install --quiet numpy pandas matplotlib scipy 2>/dev/null || \
  pip3 install --quiet --break-system-packages numpy pandas matplotlib scipy

mkdir -p bin
echo "== Compilando =="
if [ ! -f stream.c ]; then
  wget -q https://raw.githubusercontent.com/jeffhammond/STREAM/master/stream.c -O stream.c || \
  wget -q https://www.cs.virginia.edu/stream/FTP/Code/stream.c -O stream.c
fi
gcc -O3 -fopenmp -march=native -DSTREAM_ARRAY_SIZE=$N -DNTIMES=10 stream.c -o bin/stream
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=20000000 -DNTIMES=100000 stream.c -o bin/stream_bg
gcc -O2 ptrchase.c -o bin/ptrchase
[ -d gapbs ] || git clone --depth 1 https://github.com/sbeamer/gapbs.git
(cd gapbs && make -j4 pr bfs sssp >/dev/null)

run_bench() {
  case $1 in
    stream)   OMP_NUM_THREADS=4 taskset -c 0-3 bin/stream | awk -v n=$N '/^Triad/{printf "%.6f", 24*n/($2*1e6)}' ;;
    pagerank) OMP_NUM_THREADS=4 taskset -c 0-3 gapbs/pr   -g $G -n 3 | awk '/Average Time/{print $3}' ;;
    bfs)      OMP_NUM_THREADS=4 taskset -c 0-3 gapbs/bfs  -g $G -n 8 | awk '/Average Time/{print $3}' ;;
    sssp)     OMP_NUM_THREADS=4 taskset -c 0-3 gapbs/sssp -g $G -n 4 | awk '/Average Time/{print $3}' ;;
    ptrchase) taskset -c 0 bin/ptrchase 1024 50000000 2>/dev/null ;;
  esac
}

echo "workload,k,rep,time" > exp1.csv
for k in 0 1 2 3; do
  PIDS=()
  for i in $(seq 1 $k); do            # intrusos nos CPUs 4,5,6
    taskset -c $((3+i)) env OMP_NUM_THREADS=1 bin/stream_bg >/dev/null 2>&1 &
    PIDS+=($!)
  done
  [ $k -gt 0 ] && sleep 3
  for w in stream pagerank bfs sssp ptrchase; do
    for r in $(seq 1 $REPS); do
      t=$(run_bench $w)
      echo "$w,$k,$r,$t" | tee -a exp1.csv
    done
  done
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill $p 2>/dev/null || true; done
  wait 2>/dev/null || true
done
echo "OK -> exp1.csv. Proximo passo: python3 analyze.py"
