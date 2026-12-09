#!/bin/bash
# vrampeak.sh OUTFILE: every half second, the card's VRAM in use (MiB) when it exceeds the highest value seen so far,
# with the time; the last line is the peak. Runs until killed.
p=0
while :; do
  v=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
  if [ "$v" -gt "$p" ]; then p=$v; echo "$(date +%T) $v" >> "$1"; fi
  sleep 0.5
done
