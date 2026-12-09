#!/bin/bash
# Inside the container: llama-server under rocprofv3 (kernel, memory copy and HIP runtime API traces, CSV) until the
# host creates /o/stop, then SIGINT so the server exits and rocprofv3 writes its files to /o.
S=$1; shift
cd /o || exit 1
/opt/rocm/bin/rocprofv3 --kernel-trace --memory-copy-trace --hip-runtime-trace --output-format csv -d /o -o run \
  -- "$S" "$@" > /o/server.log 2>&1 &
RP=$!
while [ ! -e /o/stop ] && kill -0 $RP 2>/dev/null; do sleep 1; done
pkill -INT -x llama-server
wait $RP
echo "rocprofv3 exit $?"
