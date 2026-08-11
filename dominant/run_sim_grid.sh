#!/bin/bash

#CLINESIM_PATH="./"



c_values=(0.2 0.3)
s=0.05
for b in $(seq 20 30); do 
  for c in "${c_values[@]}"; do
  
  
      outprefix="thecline_dexp_c${c}_1_b${b}_sigmoid"
    command="./clinesim_v6 patch -asym -c $c -b $b -s1 $s -s2 -$s   -dominant   -gens 20000 -Ne -1   -o $outprefix"
	eval $command
    echo "Completed run with boundary=$b, c=$c, s=$s"
  done
  
  
done





c_values=(2) #(0.3 0.35 0.45 0.5)
s=0.05
for b in $(seq 20 30); do
  for c in "${c_values[@]}"; do
  
  
      outprefix="thecline_dexp_c${c}_1_b${b}_sigmoid"
    
    command="./clinesim_v6 patch -asym -c $c -b $b -s1 $s -s2 -$s  -dominant   -gens 20000 -Ne -1   -o $outprefix"
	eval $command
    echo "Completed run with boundary=$b, c=$c, s=$s"
  done
done



	





echo "All simulations completed."

