#!/bin/bash

CLINESIM_PATH="./"
# Array of c values
c_values=(3000 1000 500) 
#c_values=(0.42 0.45 0.46 0.5)
#0.2 0.22 0.24 0.26 0.28 0.3 0.32 0.34 0.36 0.38 0.4 0.42 0.44 0.46 0.48 0.5 

s_values=(0.05 0.1 0.15)
b_values=(15 20 30 40)

for b in "${b_values[@]}"; do
  for s in "${s_values[@]}" ; do
    for c in "${c_values[@]}"; do
      
      outprefix="thecline_dmixnorm_c${c}_1_b${b}_patch"
      


	 command="./clinesim_v6 patch  -k mixnorm -asym -s1 $s -s2 -$s -c $c -b $b -Ne -1 -gens 20000 -o $outprefix" 
      
      echo "Running: $command"
      eval $command
      echo "Completed run with boundary=$b, c=$c, s=$s"
      echo "---------------------------------------------------"
      
    done    
  done 
done



#dweibull