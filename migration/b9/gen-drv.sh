#!/bin/bash
# gen-drv.sh: copies the b12734 card drivers (b1, b3, m1, b8p, q9, ov) into migration/b9/drv with their paths
# pointed at this worktree and their container names under the b9- prefix, so a B9 queue never shares a container
# name with an older queue (a server removed by name while another queue's server was loading under the same name
# left amdgpu workers stuck in the kernel).
M=$LLAMA_B12973_TREE/migration; D=$M/b9/drv
mkdir -p $D
for d in b1 b3 m1 b8p q9 ov; do
  mkdir -p $D/$d
  for f in $M/$d/*.sh $M/$d/*.py $M/$d/*.json; do
    [ -f "$f" ] || continue
    sed -e 's#$LLAMA_TREE/migration/#$LLAMA_B12973_TREE/migration/b9/drv/#g' \
        -e 's#$LLAMA_TREE/container-args.sh#$LLAMA_B12973_TREE/container-args.sh#g' \
        -e 's/b3srv/b9-srv/g' -e "s/'^b3s-'/'^b9-'/g" -e 's/b3s-/b9-/g' -e 's/NAMEPFX:-b3s}/NAMEPFX:-b9}/g' \
        -e 's/--name ov-/--name b9-ov-/g' -e 's/name=^ov-/name=^b9-ov-/g' -e 's/CNAME:-ov-srv/CNAME:-b9-ov-srv/' \
        -e 's/NAMEPFX:-ov}/NAMEPFX:-b9-ov}/' -e 's/--name b1/--name b9-b1/g' -e 's/--name "b1/--name "b9-b1/g' \
        -e 's/b8p10-probe/b9-probe/g' \
        "$f" > $D/$d/$(basename $f)
    [ -x "$f" ] && chmod +x $D/$d/$(basename $f)
  done
done
grep -rn 'rocm-gfx803-llama/' $D && { echo "a path still points at the b12734 worktree" >&2; exit 1; }
grep -rnE -- '--name "?[a-z]' $D | grep -vE -- '--name "?b9-' && { echo "a container name outside the b9- prefix" >&2; exit 1; }
echo "drivers in $D"
