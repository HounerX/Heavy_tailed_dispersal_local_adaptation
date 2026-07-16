#!/bin/bash

#CLINESIM_PATH="./"

#Array of c values
#c_values=(0.4 0.45)

#s=0.03

#for b in $(seq 0 10); do
  #for c in "${c_values[@]}"; do
  
  
   #   outprefix="thecline_dweibull_c${c}_1_b${b}_s${s}"
    
   # command="./clinesim_v3  patch -k dweibull  -c $c -b $b -s $s  -Ne -1  -o $outprefix"
#	eval $command
 #   echo "Completed run with boundary=$b, c=$c, s=$s"
 # done
#done

#for b in $(seq 0 20); do
#	c=2
#	outprefix="thecline_dexp_c${c}_1_b${b}_s${s}"
    
 #   command="./clinesim_v3  patch  -c $c -b $b -s $s -gens 10000 -Ne -1   -o $outprefix"
#	eval $command
 #   echo "Completed run with boundary=$b, c=$c, s=$s"
 # done


c_values=(0.2 0.3)
s=0.1
for b in $(seq 1 30); do
  for c in "${c_values[@]}"; do
  
  
      outprefix="thecline_dexp_c${c}_1_b${b}_patch"
    command="./clinesim_v6 patch -asym -c $c -b $b -s1 $s -s2 -$s   -dominant   -gens 20000 -Ne -1   -o $outprefix"
	eval $command
    echo "Completed run with boundary=$b, c=$c, s=$s"
  done
  
  
done





c_values=(2) #(0.3 0.35 0.45 0.5)
s=0.1
for b in $(seq 1 30); do
  for c in "${c_values[@]}"; do
  
  
      outprefix="thecline_dexp_c${c}_1_b${b}_patch"
    
    command="./clinesim_v6 patch -asym -c $c -b $b -s1 $s -s2 -$s   -dominant   -gens 20000 -Ne -1   -o $outprefix"
	eval $command
    echo "Completed run with boundary=$b, c=$c, s=$s"
  done
done



	





echo "All simulations completed."

