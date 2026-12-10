# gfx803 wave-state debugging

Reads the GPU's own shader state during a live hang. Debugging the queue,
doorbell and interrupt layers cannot explain a dispatch that never completes,
because none of those layers can park a wave in `s_waitcnt`; the shader side has
to be read. On one host this localized a silent dispatch hang to VRAM-clock
marginality: a wave stuck in `s_waitcnt vmcnt(0)` is waiting on a vector-memory
op that never returns, which is the shader-side signature of that condition.
The tools apply to any gfx803 hang.

Everything here is read-only against `amdgpu`'s debugfs. It needs root on the
host (not in a container), and the GPU must still be enumerated.

## Why it does not kill the hung process

A hung process left alone spins in userspace with **zero** kernel-side
consequence. It is specifically tearing it down that forces a KFD queue
eviction, which fails (`qcm fence wait loop timeout expired` -> "unsuccessful
queues preemption") and leaves the GPU needing a reboot -- sometimes a
physical power-cycle, since the OS shutdown then hangs on the same state. So
`repro-and-capture.sh` captures and stops, leaving the process alive for
further inspection. Reboot when you are done looking, and expect to need
physical access.

## Files

- `wavescan.py` -- scans every SE/SH/CU/SIMD/wave slot and dumps resident
  waves: PC, current instruction, `STATUS`, `TRAPSTS` (decoded -- `MEM_VIOL`
  is the one that matters), `IB_STS` (live `vm_cnt`/`lgkm_cnt`, i.e. how many
  memory ops are actually outstanding), and `M0`. Also prints distinct PCs, so
  "one stuck wave" vs "the whole dispatch stalled" is obvious at a glance.
  Writes the minority PC to `/tmp/stuck_pc.txt` for `codedump.py`.
- `codedump.py <pid>` -- reads the code object around the stuck PC out of
  `/proc/<pid>/mem`. Code objects are mapped in the process at the same VA the
  wave's PC reports, so this needs no GPU involvement at all.
- `gprdump.py <se> <cu> <simd> <wave>` -- VGPRs/SGPRs of one wave. For the
  blit copy kernel the flat load address is `v[2:3]` and the store address is
  `v[4:5]`; reading them tells you the exact address a stalled load is waiting
  on, which is the fork between "software computed a bad address" and
  "hardware dropped a valid request".
- `repro-and-capture.sh COMMAND [ARGS...]` -- runs the workload in a
  container (`IMG`, default `rocm-gfx803:rocm10.2`; `ENGINE` docker or
  podman) until one attempt hangs, then fires `wavescan.py` and `gprdump.py`
  automatically. Run it as yourself and let it use sudo only for debugfs:
  under sudo, rootless podman will not find the image.

## Disassembling a capture

`llvm-objdump`'s raw-binary mode was not available in the ROCm 6.4.4 build; use
`llvm-mc` instead:

```sh
python3 -c 'd=open("stuck_code.bin","rb").read(); print(" ".join("0x%02x"%b for b in d[384:640]))' > hex.txt
docker run --rm -v $PWD/hex.txt:/hex.txt:ro rocm-gfx803:rocm10.2 \
    /opt/rocm/core-10.2/lib/llvm/bin/llvm-mc -arch=amdgcn -mcpu=gfx803 -disassemble /hex.txt
```

`codedump.py` dumps 1280 bytes starting 512 before the PC, so the stuck
instruction sits at byte offset 512.

## Register decoding notes

Field order comes from `gfx_v8_0_read_wave_data()` in `gfx_v8_0.c` -- read it
from the kernel source you are actually running rather than trusting this
list, it is ASIC-specific:

    0 type, 1 STATUS, 2 PC_LO, 3 PC_HI, 4 EXEC_LO, 5 EXEC_HI, 6 HW_ID,
    7 INST_DW0, 8 INST_DW1, 9 GPR_ALLOC, 10 LDS_ALLOC, 11 TRAPSTS, 12 IB_STS,
    13 TBA_LO, 14 TBA_HI, 15 TMA_LO, 16 TMA_HI, 17 IB_DBG0, 18 M0, 19 MODE

`TRAPSTS` bits 31:29 are `DP_RATE`, not an error -- `0x20000000` alone is
clean. `M0` is only meaningful if the kernel actually initializes it; the blit
copy kernel does not, so garbage there is expected and is not a finding.
