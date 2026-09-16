#!/bin/bash

#CLINESIM_PATH="./"



c_values=(0.2 0.3)
s=0.05
for b in $(seq 1 20); do 
  for c in "${c_values[@]}"; do
  
  
      outprefix="thecline_dexp_c${c}_1_b${b}_patch"
    command="./clinesim_v7 patch -asym -c $c -b $b -s1 $s -s2 -$s   -dominant   -gens auto -Ne -1   -o $outprefix"
	eval $command
    echo "Completed run with boundary=$b, c=$c, s=$s"
  done
  
  
done





c_values=(2) #(0.3 0.35 0.45 0.5)
s=0.05
for b in $(seq 1 20); do
  for c in "${c_values[@]}"; do
  
  
      outprefix="thecline_dexp_c${c}_1_b${b}_patch"
    
    command="./clinesim_v7 patch -asym -c $c -b $b -s1 $s -s2 -$s  -dominant   -gens auto -Ne -1   -o $outprefix"
	eval $command
    echo "Completed run with boundary=$b, c=$c, s=$s"
  done
done



	





echo "All simulations completed."
