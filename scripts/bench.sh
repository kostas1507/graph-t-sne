#!/usr/bin/env bash
# All measurements of the report, into results/. Then: python3 scripts/plots.py
#   bash scripts/bench.sh
set -eu
cd "$(dirname "$0")/.."
make -s
R=results
mkdir -p $R
PS="1 2 4 6 8 12 16"
HDR=kind,version,graph,n,nnz,p,m,theta,tP,tattr,ttree,tcom,twalk,tgrad,tdirect,errbeta,errFattr,errFrep,errZ,nodes,levels,hash
SUBHDR=kind,version,graph,p,N,m,theta,ttree,tcom,twalk,tdirect,errF,errZ

run() {  # run <version> <graph> <threads> [options]
  local v=$1 g=$2 p=$3; shift 3
  OMP_NUM_THREADS=$p CILK_NWORKERS=$p ./bin/tsne_$v data/$g -p $p "$@" | grep -E '^(RUN|SUB),'
}

scaling() {  # all versions, all thread counts, one graph
  run seq $1 1
  for v in pthreads openmp cilk; do for p in $PS; do run $v $1 $p; done; done
}

{ lscpu; free -h; uname -r; make -s versions; } > $R/machine.txt 2>&1 || true

echo "1. scaling on k49_norm_10NN and com-Amazon"
echo $HDR > $R/scaling.csv
for g in k49_norm_10NN com-Amazon; do scaling $g >> $R/scaling.csv; done

echo "2. predict coPapersDBLP from them, before running it"
python3 scripts/predict.py $R/scaling.csv > $R/prediction.csv
cat $R/prediction.csv

echo "3. scaling on coPapersDBLP"
scaling coPapersDBLP >> $R/scaling.csv

echo "4. outputs: beta, Fattr, Frep, Z (all versions agree: same hash in scaling.csv)"
for g in k49_norm_10NN com-Amazon coPapersDBLP; do run openmp $g 16 -r 1 -o $R/$g-out.mat > /dev/null; done

echo "5. leaf capacity m"
echo $HDR > $R/leaf.csv
for g in k49_norm_10NN com-Amazon coPapersDBLP; do
  for m in 1 2 4 8 16 32 64 128 256; do run openmp $g 16 -m $m; done
done >> $R/leaf.csv

echo "6. opening angle theta"
echo $HDR > $R/theta.csv
for g in k49_norm_10NN com-Amazon; do
  for t in 0.1 0.2 0.3 0.5 0.7 1.0; do run openmp $g 16 -t $t; done
done >> $R/theta.csv

echo "7. direct O(n^2) vs Barnes-Hut on k49_norm_10NN"
echo $HDR > $R/direct.csv
for p in 1 16; do run openmp k49_norm_10NN $p -D -r 3; done >> $R/direct.csv
echo $SUBHDR > $R/crossover.csv
for p in 1 16; do
  for N in 100 200 500 1000 2000 5000 10000 20000 38547; do run openmp k49_norm_10NN $p -s $N -D -r 5; done
done >> $R/crossover.csv

echo "8. OpenMP schedules for rows of different degree"
echo schedule,$HDR > $R/schedule.csv
for s in static static,256 dynamic,256 dynamic,4096 guided; do
  for g in com-Amazon coPapersDBLP; do
    OMP_SCHEDULE=$s run openmp $g 16 | sed "s/^/\"$s\",/"
  done
done >> $R/schedule.csv
echo "9. quadtree on the given and on a random order of the points"
echo $SUBHDR > $R/order.csv
for g in com-Amazon coPapersDBLP; do
  n=$(sed -n "s/.*,$g,\([0-9]*\),.*/\1/p" $R/scaling.csv | head -1)
  run seq $g 1 -s $n; run seq $g 1 | awk -F, -v OFS=, '{print "GIVEN",$2,$3,$6,$4,$7,$8,$11,$12,$13}'
done >> $R/order.csv

echo "10. memory bandwidth"
gcc -O3 -march=native -fopenmp scripts/stream.c -o bin/stream && ./bin/stream > $R/bandwidth.txt
echo done
