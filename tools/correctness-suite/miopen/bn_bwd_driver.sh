#!/bin/bash
# bn_bwd_driver.sh: MIOpenDriver BatchNorm backward with its own GPU-against-CPU verification (-V 1) for the shapes in
# bn_bwd_driver_cmds.txt, spatial mode, -s 0 and -s 1, including odd H*W that patches/miopen/bn-spatial-variant1-unaligned-hw-10.2.patch
# fixes. Run inside an image with the card passed through. Prints one "verification" line per passing check; a build
# failure of a run-time kernel shows as "Code object build failed".
export PATH=$PATH:/opt/rocm/bin
while read -r line; do
  echo "### $line"
  timeout 120 $line 2>&1 | grep -iE "Code object|redefinition|FAILED|verification"
done < "$(dirname "$0")/bn_bwd_driver_cmds.txt"
