#!/bin/bash
# Runs inside one container: each line of LIST is "NAME LIMIT CMD...", output to /out/NAME.log, exit code to
# /out/NAME.rc, one summary line per step to /out/batch-summary.txt. Steps already done (NAME.rc exists) are skipped.
LIST=$1
while read -r name limit cmd; do
  [ -z "$name" ] || [ "${name:0:1}" = "#" ] && continue
  [ -e /out/$name.rc ] && continue
  t0=$(date +%s.%N)
  timeout -k 10 "$limit" bash -c "$cmd" > /out/$name.log 2>&1; rc=$?
  echo $rc > /out/$name.rc
  echo "$name rc=$rc ($(awk "BEGIN{printf \"%.1f\", $(date +%s.%N)-$t0}") s)" | tee -a /out/batch-summary.txt
done < "$LIST"
