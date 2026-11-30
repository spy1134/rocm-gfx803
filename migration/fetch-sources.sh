#!/bin/bash
# Shallow clones of the release sources the ROCm 10.2 survey reads. Resumable: existing dirs are skipped.
cd "$(dirname "$0")/src" || exit 1
c() { # name url ref [extra clone args]
  local n=$1 u=$2 r=$3; shift 3
  [ -d "$n/.git" ] && { echo "skip $n"; return; }
  echo "== $n $r $(date +%T)"
  git clone -q --depth 1 --branch "$r" "$@" "$u" "$n" && echo "ok $n $(git -C "$n" rev-parse --short HEAD) $(du -sh "$n" | cut -f1)" || echo "FAIL $n"
}
c TheRock        https://github.com/ROCm/TheRock.git        therock-10.2
c rocm-systems   https://github.com/ROCm/rocm-systems.git   therock-10.2
c rocm-libraries https://github.com/ROCm/rocm-libraries.git therock-10.2
c llvm-project   https://github.com/ROCm/llvm-project.git   therock-10.2
c AMDMIGraphX    https://github.com/ROCm/AMDMIGraphX.git    rocm-10.2
c pytorch        https://github.com/pytorch/pytorch.git     v2.15.0
c vision         https://github.com/pytorch/vision.git      v0.29.2
c audio          https://github.com/pytorch/audio.git       v2.11.1
c ollama         https://github.com/ollama/ollama.git       v0.40.19
echo "FETCH DONE $(date +%T)"
