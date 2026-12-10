# Source survey, 2026-11-29

**Later results supersede these verdicts.** The survey was written before anything was built or run on the 10.2
stack. Where a phase measured something different, the phase's results file is right and the survey is not. The
main cases:

- `runtime.md` expected HIP to come up once ROCR accepted the card. A1 found a third defect: ROCR 10.2 advertises
  image support for every agent, but its addrlib no longer covers VI (gfx8), so CLR's device set-up failed. A ROCR
  patch stops gfx7/8 from advertising images (decision D9; [a1.md](../results/a1.md)). Its SDMA finding was right
  and became a patch in R5 ([sdma.md](../results/sdma.md)).
- `blas.md` carried the Tensile WorkGroupMapping rewrite (`wgm-miscompute.sh`). The real defect is a VGPR clash in
  the kernel writer; R1 replaced the rewrite with a kernel-writer patch ([r1.md](../results/r1.md)). The small-GEMM
  assembly patch was retired by measurement (D6, [a4.md](../results/a4.md)).
- `miopen.md`: A5 re-decided all six patches on the card ([a5.md](../results/a5.md)).
- `pytorch.md`: the wave-size question was settled by one global patch (D7, [a6.md](../results/a6.md)).
- `llvm.md`: the four compiler patches were re-ported in A3; six more came later (0005-0010, R1-R4).
- `llama-core.md` and `ollama-wrapper.md`: the patch set was ported and re-measured in B2-B7 and again on b12973 in
  B9; B3 chose upstream's MoE cache, extended with a calibrated list and fixed placement (patch 140 re-ported onto
  it) ([b3.md](../results/b3.md)).

Line and section numbers that the survey cites in `docs/FINDINGS.md`, `docs/STACK.md` and `docs/KERNEL_BUGS.md`
refer to their 6.4.4 versions, as they stand on the
[`rocm-6.4.4` branch](https://github.com/spy1134/rocm-gfx803/tree/rocm-6.4.4/docs); the 10.2 versions are
reorganised.

One file per area: every patch of the 6.4.4 stack checked against the sources of the target releases (ROCm 10.2 at
tag `therock-10.2`, PyTorch 2.15.0, llama.cpp b12734, Ollama 0.40.19), with the file and line each verdict rests
on.

These are working notes. They come from reading source and from dry-run apply checks. Nothing in them was built or
run on a card, and statements taken from other projects are marked as unverified.

Paths such as `src/`, `src-old/` and `schaka/` are local checkouts of the sources named in each file (the target
releases, the 6.4.4-era files, and an export of Schaka/rocm-gfx803's main branch); they are not part of this
repository. "Schaka" refers to https://github.com/Schaka/rocm-gfx803, the project this one started from.
