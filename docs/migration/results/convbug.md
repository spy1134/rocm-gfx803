# Intermittent wrong input gradient in conv_check16 r2 fp32 (2560 -> 1280, 16x16)

## Result

Measured 2026-12-12 on the R6 base (`rocm-gfx803:rocm10.2-r6`; R5 shows it too). **Open: no fix.** The defect
is narrowed to the moment it happens and the instruction it hits, but not to a layer that can be patched.

- The bad case: `conv_check16.py r2 fp32`, shape N=1 C=2560 -> K=1280, 16x16, 3x3, pad 1. The forward pass is
  always right. In about one run in four the backward-data (input gradient) result is wrong: relative error
  9e-4 to 6e-1, or single elements near 1e+35. Every other shape of the suite, and this shape's weight gradient, were
  right in every run measured.
- It happens only on the **first** execution of that convolution after MIOpen's Find for it, in a process that
  has run the suite's earlier shapes first. Each later call in the same process (hundreds measured) is right. A
  process that runs only this shape (Find, then the first call) is right in 40 of 40 runs.
- The wrong numbers come from one GEMM: the `GemmBwdRest` solver's rocBLAS `sgemm` N,T call (M=256, N=23040,
  K=1280), which the gfx803 SGEMM shim serves with `gfx803_sgemm_g_kernel<4, 32, false, true, false, float>`.
  The `Col2Im` step after it is right on the data the GEMM leaves behind.
- Inside that kernel, the wrong values are the four outputs that each thread accumulates in the **first FMA group
  after each `s_waitcnt lgkmcnt(2)`** of the k loop (one row slot of the thread's 4x4 tile), in workgroups of the
  first wave of dispatch. The error size (often one product's worth) says those FMAs read an operand that the LDS
  load ahead of them had not yet delivered. A build with the FMA order of the k loop reversed moves the wrong
  outputs to the other end of the tile (the new first group); a build with the stores of the epilogue reversed
  does not move them. The compiled k loop's waits are correct by the ISA rules (two LDS loads may be outstanding;
  the group reads the registers of the two loads issued before them).

The conv_check16 tool reported BAD on stdout and still exited 0, so a gate that checked its exit status passed
over this; it now exits 1 when any shape is BAD.

## What is needed to see it

Counts are first calls with the error, 16 runs each unless noted, one fresh process and a fresh MIOpen user database
per run (so Find runs every time), the suite's earlier shapes run first:

| variant | bad |
|---|---|
| R6 as shipped | 5/16 |
| `MIOPEN_NAIVE_TIMEOUT=0` (the naive solver's Find run finishes before the GEMM) | 3/16 |
| `GPU_MAX_HW_QUEUES=1` | 4/16 |
| `CLR_GFX8_TC_INVALIDATE=0` (the per-dispatch L1 invalidate off) | 6/16 |
| MIOpen's 2.6 MB naive scratch never freed (hipFree interposed) | 9/16 |
| that hipFree replaced by `hipDeviceSynchronize` | 5/16 |
| `MIOPEN_DEBUG_CONV_DIRECT_NAIVE_CONV_BWD=0` (naive backward solver not evaluated in Find) | 0/16 |
| `GFX803_SGEMM_SHIM_DISABLE=1` (rocBLAS's own kernel takes the GEMM) | 0/16 |
| shim built with `-mllvm -amdgpu-waitcnt-forcezero` (every wait drains all counters) | 0/16 |
| shim with the epilogue store order reversed | 2/16, same row slot |
| shim with the k-loop FMA order reversed | 4/16, row slot moves to the new first group |

Two conditions are necessary in these runs: MIOpen's naive backward solver is evaluated during Find (it runs a
166 ms reference kernel just before the GEMM), and the shim's kernel takes the GEMM. Neither is sufficient alone.

These do **not** reproduce it, with the same GEMM, the same data and `gold.bin` bit comparison:

- the GEMM alone in a fresh process, 120 processes, and in loops (thousands of calls);
- MIOpen's own naive backward kernel (its code object, taken from MIOpen's kernel cache, same problem size) right
  before the GEMM, on the same stream or on a second stream, reading the GEMM's own inputs or not, with the inputs
  freshly allocated or not, with a 2.6 MB buffer freed between the two: 0 of 380 GEMMs;
- MIOpenDriver running the naive backward solver in a second process beside 3000 GEMMs;
- creating and destroying HSA queues while four GEMMs run (each forces the scheduler to preempt the running
  queue): 0 of 800 outputs;
- the full sequence with a host thread polling KFD's sysfs every 0.5 ms (0/16): that host load alone hides it.

No KFD queue eviction happens during the target's backward pass in the sampled runs (evicted_ms unchanged,
queue count unchanged), and the kernel log is clean in every run.

## Where it is not

- **MIOpen's solvers and kernels:** the naive solver writes only its scratch (its output is redirected there in
  Find); `GemmBwdRest`'s plan (sizes, leading dimensions, workspace) is the same on the first and later calls;
  `Col2Im` is right on the GEMM's output.
- **The shim's source:** the kernel's barrier structure is write LDS, barrier, read LDS, barrier; the compiled
  waits match it; the same kernel is right on every later call and in every standalone run.
- **The CLR TC-invalidate patch:** turning its invalidate off leaves the rate unchanged.
- **The free of MIOpen's scratch buffer right before the GEMM:** never freeing it leaves the error in place.

## Open

What turns the first FMA group after an LDS wait into a stale read in this one situation. The evidence fits a
timing race in the hardware's LDS return path (the s_waitcnt counter released before the VGPR write lands) that
something in the state the earlier suite leaves behind provokes; draining every counter hides it, but so does
host-side load, so that build proves nothing on its own. There is no other GPU here to tell gfx803-only from
generic, and the bug cannot be made to show up outside the full PyTorch + MIOpen sequence, so there is no
reproducer to give upstream yet. A source fix would need that reproducer first.

Next steps, in order: reproduce outside PyTorch by replaying the whole HIP call sequence of a bad run (the
rocprofv3 HIP trace of one is kept); then bisect the suite's earlier shapes to the one that matters; then test the
LDS-return race directly with a kernel that compares the first FMA group's operands against a reread after a full
drain.

## Impact and mitigation

The error appears only when MIOpen runs Find for this convolution in the process, that is with an empty or
mismatched user find database. After a Find, MIOpen stores the choice and later processes skip Find and the naive
run, so a training run can get at most one bad input gradient per layer shape, on the first step of a process
that runs Find. `MIOPEN_DEBUG_CONV_DIRECT_NAIVE_CONV_BWD=0` (or a populated find database) avoids the trigger;
it is a mitigation, not a fix, and the shipped images do not set it.

## Tool change

`tools/correctness-suite/pytorch/conv_check16.py` exits 1 when any shape is BAD (it printed BAD and exited 0).
