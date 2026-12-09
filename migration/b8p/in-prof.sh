#!/bin/bash
# Runs inside the container: llama-server under legacy rocprof with the HIP API trace (copies and synchronizations,
# not only kernels), until the host creates /o/stop; then a clean SIGINT so the server exits and rocprof writes its
# trace to /o. Args: SERVER_BIN, then llama-server arguments.
S=$1; shift
cd /o || exit 1
/opt/rocm/bin/rocprof --hip-trace --stats -o /o/run.csv "$S" "$@" > /o/server.log 2>&1 &
RP=$!
while [ ! -e /o/stop ] && kill -0 $RP 2>/dev/null; do sleep 1; done
pkill -INT -x llama-server
wait $RP
echo "rocprof exit $?"
