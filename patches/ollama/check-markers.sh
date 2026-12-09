#!/bin/bash
# check-markers.sh MARKERS TREE SRC: every marker of tree TREE (cpu or hip) must occur in SRC exactly the expected
# number of times. A patch that Ollama's applier skipped, or applied to the wrong text, leaves a count of 0, and
# `git apply` on its own reports success for some of those cases, so Dockerfile-Ollama trusts only these counts.
M=$1 T=$2 S=$3 bad=0
while IFS=$'\t' read -r p t f s n; do
  case $p in ''|'#'*) continue;; esac
  [ "$t" = "$T" ] || continue
  c=$(grep -cF -- "$s" "$S/$f" 2>/dev/null || true)
  [ "$c" = "$n" ] || { echo "$p was not applied: $f has '$s' $c times, expected $n" >&2; bad=1; }
done < "$M"
[ $bad = 0 ] && echo "markers ($T): all present"
exit $bad
