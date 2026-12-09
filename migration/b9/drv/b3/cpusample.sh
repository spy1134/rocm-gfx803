#!/bin/bash
# cpusample.sh OUTFILE: every 10 s, the CPU (in cores) of every process except the measured llama-server, its bench
# client and this sampler, from top's second frame (instantaneous), one number per line, until killed.
while :; do
  top -b -n 2 -d 3 -w 512 | awk '/^top -/{f++} f==2 && $1 ~ /^[0-9]+$/ && $12 !~ /^(llama-server|python3|top|cpusample\.sh|sleep)$/ {s+=$9} END {printf "%.2f\n", s/100}' >> "$1"
  sleep 7
done
