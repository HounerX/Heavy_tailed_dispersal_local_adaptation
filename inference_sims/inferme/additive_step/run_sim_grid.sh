#!/bin/bash

CLINESIM_PATH="./"
# Array of c values
c_values=($(seq 0.20 0.02 1.00) 2)

s_values=(0.05 0.1)

b_values=($(seq 15 20) 30 40)


for b in "${b_values[@]}"; do
  for s in "${s_values[@]}" ; do
    for c in "${c_values[@]}"; do
      
      outprefix="thecline_dexp_c${c}_1_b${b}_patch"
      


	 command="./clinesim_v7 patch  -asym -s1 $s -s2 -$s -c $c -b $b -Ne -1 -gens auto -o $outprefix" 
      
      echo "Running: $command"
      eval $command
      echo "Completed run with boundary=$b, c=$c, s=$s"
      echo "---------------------------------------------------"
      
    done    
  done 
done



#dweibull