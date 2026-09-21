#!/bin/bash

CLINESIM_PATH="./"
# Array of c values
c_values=(0.35)

s_values=(0.05)

b_values=($(seq 0 20) 30 40)


for b in "${b_values[@]}"; do
  for s in "${s_values[@]}" ; do
    for c in "${c_values[@]}"; do
      	
      outprefix="thecline_dweibull_c${c}_1_b${b}_patch"
      


	 command="./clinesim_v7 patch -k dweibull -asym -s1 $s -s2 -$s -c $c -b $b -Ne -1 -gens auto -o $outprefix" 
      
      echo "Running: $command"
      eval $command
      echo "Completed run with boundary=$b, c=$c, s=$s"
      echo "---------------------------------------------------"
      
    done    
  done 
done



#dweibull