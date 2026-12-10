# tools/gate/compiler

Card reproducers for the gfx8 code generation patches of the ROCm 10.2 stack (`patches/llvm/*-10.2.patch`)
and for comgr's embedded device libraries (`patches/device-libs`). Each one exits 0 when the code is right
and 1 when it shows the bug, so it drops into a script. They use HIP only.

`build.sh IMAGE OUT` compiles them with that image's hipcc into `OUT/bin` (and their gfx803 assembly into
`OUT/*.s`), together with `../../correctness-suite/pytorch/rocprim_merge_sort_repro.hip` as `mergesort`. No card
is needed. To run one on the card, in a fresh container with the kernel-log check, use the runtime probes' runner `tools/gate/runtime/run.sh`:

```sh
tools/gate/compiler/build.sh rocm-gfx803:rocm10.2 OUT
GPU_LOCK=/path/to/gpu.lock tools/gate/runtime/run.sh step rocm-gfx803:rocm10.2 OUT clamp 120 -- /out/bin/clamp
```

Build the stock-compiler binaries in an image with the stock compiler and run them there, so that every
binary runs with the compiler libraries it was built with.

| file | patch | right | wrong |
|---|---|---|---|
| `kernarg.hip` | 0001 | every lane of a non-inlined function that makes a generic pointer to its own stack gets its sum | the callee reads the private aperture base from address 0xc0: a GPU memory access fault |
| `kernarg.hip trap` | 0001 | a non-inlined `__builtin_trap()` ends the process with a trap report | the queue pointer is read from address 0xc8: a memory access fault instead of the trap |
| `flatlds.hip` | 0002 | values written and read through a generic pointer that a non-inlined function returns into LDS, with M0 as the wave finds it and after M0 was set to 0 | with M0 below the address the accesses are dropped: loads return 0. The stock compiler also needs 0001 here, so without both patches the callee faults first |
| `dynlds.hip` | 0003 | the static `mode` survives a 4-byte store into dynamic LDS (fp16 and fp32, inline and in a non-inlined function) | dynamic LDS at byte 2: the store in the function lands at byte 0 and `mode` reads 5.96e-05 (the inline store is split into byte stores by LLVM 24 and stays right) |
| `clamp.hip` | 0004 | saturating subtract of 1000 and add of 65536 match the host | the results wrap |
| `mergesort` | 0004 | rocPRIM's merge sort: 0 out of order, 0 values wrong at 1,100, 3,000 and 300,000 items | out-of-order keys and detached values from about 1,024 items |
| `m0call.hip` | 0005 | LDS store and load after a call to a non-inlined function that writes M0 (indexing a vector held in registers) land in all 64 lanes | the function returns with its own M0 (the index, 0); the caller's LDS store after the call is dropped and its load returns 0 in all 64 lanes |
| `rtclaunch.hip` | device-libs, through comgr | a hiprtc-compiled kernel prints from 1 and 64 lanes and every launch returns | the launch never returns: run it under a time limit |

The `trap` mode and the stock binaries of `kernarg` and `flatlds` end in a trap or a GPU memory fault by
design. Run each of them once and read the kernel log afterwards; when the card also drives the desktop, run
them last.
