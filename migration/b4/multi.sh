#!/bin/bash
# multi.sh NAME 'LIB...' CMD...: one card step (one container) that runs CMD once per library, in the order given:
# the container copies the image's /opt/b1/bin to /tmp/b, puts libs/LIB/libggml-hip.so in place (b2img = the image's
# own) and runs CMD there with LD_LIBRARY_PATH=/tmp/b. CMD is a shell command line; $LIB names the library. The
# load average is printed before and after each library's run. ROUND (default 1) names the round.
. "$(dirname "$0")/lib.sh"
name=$1 libs=$2; shift 2
cmd="$*"
cat > "$B/multi-$name.sh" <<EOS
set -u
cp -a /opt/b1/bin /tmp/b
export LD_LIBRARY_PATH=/tmp/b
for LIB in $libs; do
  if [ \$LIB = b2img ]; then cp /opt/b1/bin/libggml-hip.so /tmp/b/; else cp /libs/\$LIB/libggml-hip.so /tmp/b/; fi
  echo "=== LIB \$LIB load before \$(cut -d' ' -f1-3 /proc/loadavg)"
  cd /tmp/b && $cmd
  echo "=== LIB \$LIB rc \$? load after \$(cut -d' ' -f1-3 /proc/loadavg)"
done
EOS
waitquiet
# shellcheck disable=SC2086
step "m-$name-r${ROUND:-1}" "${SECS:-3000}" docker run --rm --name "b4s-m-$name" $GFX803_ARGS_STR ${DENV:-} \
  -v "$R/ollama:$R/ollama:ro" -v "$B/libs:/libs:ro" -v "$B/multi-$name.sh:/multi.sh:ro" \
  --entrypoint bash "$IMG" /multi.sh
