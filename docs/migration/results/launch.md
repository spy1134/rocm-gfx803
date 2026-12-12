# LN: idle time between decode kernels (cache-maintenance slot only where a stale line can exist)

## Result

Measured 2026-12-11 on the RX 590, headless, against `rocm-gfx803-ollama:latest` (bbd643ebf304). Branch
perf-launch (from main 1451737). No llama.cpp patch and no image change: the lever found is in ROCclr, so it was
built as a scratch `libamdhip64` and bind-mounted into the shipped image, as a draft on top of
`patches/clr/clr-gfx8-tc-invalidate-10.2.patch`. Folding it into the base image is a separate decision.

At one generated token, Gemma 4 26B-A4B issues 973 kernel dispatches, Qwen3.6 35B-A3B 1,306 and Qwen3.5 9B 625. On
the device, almost every pair of consecutive kernels is separated by 4.6-6 us of idle time. That is 4.9, 6.9 and
3.6 ms per token, 12-22% of the token. About a third of each gap is the PM4 slot that the gfx8 stale-cache fix puts
ahead of every dispatch. The slot is needed only behind a kernel that can leave a stale line, and decode kernels
mostly cannot. With the slot limited to those (the draft below), on the same image and with the same arguments as
Ollama (headless, 3 chat prompts x 160 greedy tokens; mean tok/s of three rounds, each run started and ended at
load under 4, default and draft interleaved; the rounds agree within 0.6%):

| model | slot on every dispatch | slot only behind cache-keeping kernels | change | slot off (unsafe, upper bound) |
|---|---|---|---|---|
| Gemma 4 26B-A4B (64k tag, hot list) | 37.46 | 39.88 | +6.5% | 40.33 (see below) |
| Qwen3.6 35B-A3B (32k tag, hot list) | 40.46 | 43.95 | +8.6% | 45.52 (see below) |
| Qwen3.5 9B (32k tag) | 34.46 | 36.04 | +4.6% | 36.46 |

Greedy text is identical to the stock library in every run (four rounds with the draft) for all three models. The stale-cache probes pass
with the draft library: loadpaths 0 stale in all 24 cells over 1,000 trials; splitk 0 of 5,529,600 elements wrong;
tcgraph 0 of 1,000 for direct launches and for graph replays; tccross 0 in every mode and size. The control run
with the fix off still shows 299 and 296 of 300 stale.

In a kernel-trace profile of the same decode (127 tokens), the gaps under 8 us per token drop from 4.90 to 3.45 ms
(Gemma), from 6.93 to 4.89 ms (35B) and from 3.55 to 2.44 ms (9B). 73-79% of them now fall in a bucket with a mean
of 3.45 us instead of about 5.7 us. Kernel busy time is unchanged.

"Slot off" for Gemma and the 35B is not the plain `CLR_GFX8_TC_INVALIDATE=0` run: that run decodes garbage from the
first token. The figure comes from a test build in which patch 156's descriptors set word3 bit 27 (see below),
which gives coherent text identical to the stock run.

## Where the gap comes from

A HIP microbenchmark (`s_memrealtime` stamps written by each kernel, no profiler) gives, for back-to-back tiny
kernels on one stream on the shipped image:

- gap from the end of one kernel to the first wave of the next: 4.80 us; 3.36 us with `CLR_GFX8_TC_INVALIDATE=0`;
- host launch call: 1.3 us per kernel. The host runs ahead of the device, so the host is not the limit. A profile
  with the HIP API trace shows the launch call for kernel N+1 returning long before kernel N ends, except right
  after a CPU split: 115 such host-bound gaps per Gemma token and 244 per 35B token, against 804 and 1,014
  device-bound ones;
- a kernel that loads its arguments from pinned host memory spends 0.8-0.96 us on that first scalar load; from
  VRAM it takes 0.42 us;
- a buffer_wbinvl1_vol + s_dcache_inv at kernel entry, done by the kernel itself, costs nothing measurable.

The same split at the raw HSA level (hand-built AQL packets, agent-scope fences, barrier bit set), back-to-back
gap:

| between two dispatches | gap |
|---|---|
| nothing | 2.88 us |
| an empty vendor-specific AQL packet | 4.16 us |
| the slot with only CS_PARTIAL_FLUSH | 4.16 us |
| the slot with only the vector-L1 invalidate | 4.64 us |
| the slot as ROCclr writes it (flush, L1 + K-cache invalidate, release) | 5.12 us |
| the same with the ACQUIRE_MEM poll interval at 1 instead of 10 | 4.48 us |

The vendor packet itself costs 1.28 us: the command processor has to leave the AQL fast path. The flush costs
nothing on top. The invalidate costs 0.5-1 us.

Levers tried and dropped:

- **Poll interval of the ACQUIRE_MEM.** It saves 0.64 us per dispatch in raw HSA, but nothing through HIP: the
  gap is 4.80 us at intervals 10, 4 and 1. End to end at interval 1: Gemma 37.53 vs 37.57, 35B 40.39 vs 40.34, 9B
  34.76 vs 34.56. The probes pass, but there is no gain.
- **`ROC_CPU_WAIT_FOR_SIGNAL` and active wait.** On this image HIP already spins in ROCr; there is no interrupt
  wake to remove.
- **HIP graphs.** On gfx7/8 a graph replays through the per-command path (part of the stale-cache fix), so it issues
  the same packets.
- **Kernel arguments in VRAM.** In raw HSA the gap drops to 2.40 us and a tiny kernel to 0.64 us from 1.28 us. In
  HIP this needs a ROCclr change, plus proof that host writes through the small (256 MiB) BAR window reach VRAM
  before the dispatch. Not built.

## Why the slot can be skipped

`clr-gfx8-tc-invalidate-10.2.patch` exists because, on gfx803 with MEC firmware 730, the command processor does not
invalidate the vector L1 and scalar cache at a dispatch boundary. `tools/tc-staleness/loadpaths.hip` shows which
lines survive: only lines fetched by a MUBUF/MTBUF load or a scalar buffer load through a descriptor whose word3
bit 27 is clear. Flat loads and `s_load` never read a stale line. A kernel with no such instruction cannot leave a
stale line behind.

In llama.cpp decode, the only kernels with buffer instructions are patch 156's paired-dot mat-vecs.
`gcn4_rsrc` in `mmvq-gcn4.cuh` builds their descriptors with word3 0x00020000 (bit 27 clear). Disassembly of the
145 gfx803 code objects in `libggml-hip.so` shows no other buffer instruction. Two test builds confirm it:

- with word3 0x08020000 (bit 27 set) in `gcn4_rsrc` and the fix on, speed and text are those of the stock build
  (Gemma 37.52, 35B 40.41, 9B 34.57);
- the same build with `CLR_GFX8_TC_INVALIDATE=0` decodes text identical to the stock run at 40.33 / 45.52 / 36.35
  tok/s (+7.3 / +12.8 / +5.2%).

So patch 156's descriptors are the only source of stale lines in decode for these models, and only the dispatches
that follow one of its kernels need the slot. That is 21-27% of decode dispatches.

## The draft

`clr-gfx8-tc-producers-only-10.2.patch` (on top of the TC patch; default on, `CLR_GFX8_TC_PRODUCERS_ONLY=0` restores
a slot ahead of every dispatch):

- When a gfx8 code object loads, `Program::setKernels` scans each kernel's code once. A kernel with no MUBUF,
  MTBUF or SMEM buffer instruction and no `s_setpc`/`s_swappc` is marked as unable to keep lines; a call is treated
  as a buffer instruction because the callee's code is not scanned. Every dword is tested, so data words can only
  add false positives. Kernels that were not scanned stay marked as able to keep lines.
- A queue that dispatches a kernel able to keep lines counts as pending on the device until it puts a slot behind
  that kernel. A kernel dispatch on any queue gets the slot while any queue is pending; a slot on another queue
  cannot order itself behind that kernel.
- A dispatch also gets the slot when the process has taken memory from the runtime (host or device allocation,
  host registration, SVM) since this queue's last slot.
- The slot in `releaseGpuMemoryFence()` and at event records is unchanged.

Gap with the draft: tiny kernels 3.20 us (stock 4.80), 5 us spin kernels 4.00 (5.60), a chain of 144-workgroup
kernels 3.68 (5.28); launch + synchronize round trip 18.3 us (20.9).

Not covered, as with the per-dispatch slot: a kernel of another process running on the same CUs at the same time
as ours. The per-dispatch slot does not exclude that case either.

## What is left

- Patch 156's kernels still get a slot behind them, because the code scan sees a MUBUF load and cannot see the
  descriptor's bit 27. With bit 27 set in `gcn4_rsrc` they cannot keep lines either: the bit-27 build shows the
  same speed and the same text with the fix on. A way for a kernel to declare that its buffer loads are
  non-temporal, honoured by the scan, would take Gemma and the 35B from the draft's +6.5 / +8.6% toward the +7.8
  / +12.5% of the fix-off bound. That needs both halves: patch 156 setting the bit, and a scan that can tell.
- Kernel arguments in VRAM (above).
- The remaining gap of about 3.2-3.5 us per dispatch is the command processor's own dispatch cost on this
  firmware. Fewer dispatches (fusions such as patches 163-166) are the other way to cut it.
