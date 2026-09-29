#!/bin/bash



g++ -O3 -std=c++17 -I ../../../src/Eigen/ ../../../src/clinesim_v7.cpp -o clinesim_v7


# Number of independent replicates per parameter combination
N_REPS=10

# Parameter values
c_values=(0.2 0.3)
s_values=(0.05 0.1)
b_values=(15 40)
Ne_values=(100 1000 10000)

# Starting seed
seed=1001

for b in "${b_values[@]}"; do
for s in "${s_values[@]}"; do
for c in "${c_values[@]}"; do
for Ne in "${Ne_values[@]}"; do
for rep in $(seq 1 "$N_REPS"); do

    rep_pad=$(printf "%03d" "$rep")

    outprefix="thecline_dexp_c${c}_1_b${b}_N${Ne}_rep${rep_pad}_patch"

    command="./clinesim_v7 patch \
-asym \
-s1 $s \
-s2 -$s \
-c $c \
-b $b \
-Ne $Ne \
-gens 30000 \
-seed $seed \
-o $outprefix"

    echo "Running: $command"
    eval "$command"

    echo "Completed run with boundary=$b, c=$c, s=$s, Ne=$Ne, rep=$rep_pad, seed=$seed"
    echo "---------------------------------------------------"

    # Different seed for the next run
    seed=$((seed + 1))

done
done
done
done
done