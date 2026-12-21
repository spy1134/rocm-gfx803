# LN: idle time between decode kernels (cache-maintenance slot only where a stale line can exist)

## Result

Measured 2026-12-11 on the RX 590, headless, against `rocm-gfx803-ollama:latest` (bbd643ebf304). Branch
perf-launch (from main 1451737). No llama.cpp patch: the lever found is in ROCclr. It is
`patches/clr/clr-gfx8-tc-producers-only-10.2.patch`, applied after `clr-gfx8-tc-invalidate-10.2.patch` by
`build-clr.sh`; it was built as a scratch `libamdhip64` and mounted over the one in the shipped image. The R6 base
carries it ([r6.md](r6.md)), and it ships in `rocm-gfx803-ollama:latest` from perf3 on ([perf3.md](perf3.md)).

At one generated token, Gemma 4 26B-A4B issues 973 kernel dispatches, Qwen3.6 35B-A3B 1,306 and Qwen3.5 9B 625. On
the device, almost every pair of consecutive kernels is separated by 4.6-6 us of idle time. That is 4.9, 6.9 and
3.6 ms per token, 12-22% of the token. About a third of each gap is the PM4 slot that the gfx8 stale-cache fix puts
ahead of every dispatch. The slot is needed only behind a kernel that can leave a stale line, and decode kernels
mostly cannot. With the slot limited to those, on the same image and with the same arguments as Ollama (hot expert
lists, three prefetch slots; mean tok/s of two rounds, stock and patched library interleaved, the rounds agree
within 0.4%):

| model | slot on every dispatch | slot only where needed | change | slot off (unsafe, upper bound) |
|---|---|---|---|---|
| Gemma 4 26B-A4B (64k tag), 3 chat prompts x 160 tokens | 37.44 | 39.60 | +5.8% | 40.33 (see below) |
| Gemma 4, after prompts of 189 and ~2,200 tokens | 37.57 | 39.83 | +6.0% | |
| Qwen3.6 35B-A3B (32k tag), 3 chat prompts | 40.45 | 43.96 | +8.7% | 45.52 (see below) |
| Qwen3.6 35B, after prompts of 189 and ~2,200 tokens | 39.90 | 43.16 | +8.2% | |
| Qwen3.5 9B (32k tag), 3 chat prompts | 34.61 | 35.86 | +3.6% | 36.46 |

Greedy text is identical to the stock library in every request. The long prompts run the expert copy streams of
patches 154 and 155; prompt reads are unchanged (2,200 tokens: Gemma 460-461 against 459-464 tok/s, 35B 581-589
against 582-585). The stale-cache probes pass with the patched library, each with a control run that has the fix
off and shows the cell can see a stale line:

- `tools/gate/runtime/tcprod.hip`, written for this change: lines left by a buffer-load kernel and read again after
  a rewrite, on pages from `hipMalloc`, `hipHostMalloc` (coherent and not), `hipHostRegister` and
  `hipMallocManaged`, 0 of 2,000 each (control 300 of 300); buffer-load lines read by a flat reader, flat-load
  lines read by a buffer reader, and buffer-store lines, each with a non-keeper kernel in between, 0 of 2,000
  (control 299-300 of 300); cross-stream readers ordered by an event recorded with `hipEventDisableSystemFence` or
  by a host flag, with a non-keeper kernel behind the producer, 0 of 200,000 on 2 streams, on 8 streams over the 4
  hardware queues, and on 8 streams under queue eviction (control 300 of 300). Lines left by flat stores and flat
  atomics are 0 even in the control: neither leaves a line that a later dispatch can read stale.
- loadpaths 0 stale in every cell over 1,000 trials (control 299 and 296 of 300); splitk 0 of 5,529,600 elements
  wrong; tcgraph 0 of 1,000 for direct launches and for graph replays; tccross 0 in every mode and size.

In a kernel-trace profile of the same decode (127 tokens, with an earlier build of the same rule), the gaps under
8 us per token drop from 4.90 to 3.45 ms (Gemma), from 6.93 to 4.89 ms (35B) and from 3.55 to 2.44 ms (9B). 73-79%
of them now fall in a bucket with a mean of 3.45 us instead of about 5.7 us. Kernel busy time is unchanged.

"Slot off" for Gemma and the 35B is not the plain `CLR_GFX8_TC_INVALIDATE=0` run: that run decodes garbage from the
first token. The figure comes from a test build in which patch 156's descriptors use MTYPE_NC (see below), which
gives coherent text identical to the stock run.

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
invalidate the vector L1 and scalar cache at a dispatch boundary. `tools/tc-staleness/loadpaths.hip` and the
`tcprod` cells show which lines survive: only lines fetched or stored by a MUBUF/MTBUF instruction or a scalar
buffer load through a descriptor whose MTYPE (word3 bits 29:27) is 0, MTYPE_NC_NV, the non-volatile type that the
volatile-only invalidate keeps. Flat loads, flat stores, flat atomics, `s_load` and buffer loads through an MTYPE_NC
descriptor leave none ([b27.md](b27.md)), although any later load, a flat one too, can hit a line an MTYPE_NC_NV
instruction left. A kernel with no such instruction cannot leave a stale line behind.

In llama.cpp decode, the only kernels with buffer instructions are patch 156's paired-dot mat-vecs.
`gcn4_rsrc` in `mmvq-gcn4.cuh` built their descriptors with word3 0x00020000 (MTYPE 0). Disassembly of the 145
gfx803 code objects in `libggml-hip.so` shows no other buffer instruction. Two test builds confirm it:

- with word3 0x08020000 (MTYPE_NC) in `gcn4_rsrc` and the fix on, speed and text are those of the stock build
  (Gemma 37.52, 35B 40.41, 9B 34.57);
- the same build with `CLR_GFX8_TC_INVALIDATE=0` decodes text identical to the stock run at 40.33 / 45.52 / 36.35
  tok/s (+7.3 / +12.8 / +5.2%).

So patch 156's descriptors are the only source of stale lines in decode for these models, and only the dispatches
that follow one of its kernels need the slot. That is 21-27% of decode dispatches. Patch 168 gives them MTYPE_NC
and the scan below proves it from the descriptor constant, so decode then needs no slot at all ([b27.md](b27.md)).

## The change

`clr-gfx8-tc-producers-only-10.2.patch` (default on, `CLR_GFX8_TC_PRODUCERS_ONLY=0` restores a slot ahead of every
dispatch; the patch header has the full account):

- When a gfx8 code object loads, `Program::setKernels` scans each kernel's code once. A kernel counts as able to
  keep lines if it has a MUBUF store, atomic or format load, an MTBUF or MIMG instruction, a scalar buffer load, a
  scalar store or `s_dcache_wb`, or a call (the callee's code is not scanned); `buffer_wbinvl1(_vol)` only
  invalidate and do not count. A MUBUF load does not count when the scan proves, over the kernel's control-flow
  graph, that word3 of its descriptor is an MTYPE_NC constant on every path ([b27.md](b27.md)). A kernel the decoder
  cannot follow falls back to testing every dword, where a data word can only add a false positive. Kernels that
  were not scanned count as able.
- A queue that dispatches such a kernel is listed on the device. It leaves the list only once a slot behind the
  kernel has retired, that is once the hardware queue's read index has passed it. While any other queue is listed,
  every kernel dispatch gets a slot. A slot that is only enqueued orders nothing for another queue, so this covers
  a consumer however it was ordered after the producer: an event with or without a system fence, a host callback,
  an IPC event, or a host thread polling a flag.
- A queue that leaves its hardware queue while idle and has no retired slot behind its last such kernel moves the
  device epoch; a queue that switches hardware queues with work possibly running (HIP graph streams) puts the slot
  on the old queue first; a destroyed queue leaves the list.
- The epoch also moves after every allocation or mapping the runtime makes (host, device, SVM, VMM, IPC, interop),
  and a queue puts a slot ahead of its next kernel when the epoch has moved since its last slot. This keeps what
  the per-dispatch slot gave new pages: whether another process's lines can be hit on gfx8 is not proven either
  way, and allocations are rare.
- The slot in `releaseGpuMemoryFence()` and at event records is unchanged; HIP graphs replay through the classic
  executor, so their kernel nodes follow the same rule.

Gap with the rule (measured with an earlier build of it): tiny kernels 3.20 us (stock 4.80), 5 us spin kernels
4.00 (5.60), a chain of 144-workgroup kernels 3.68 (5.28); launch + synchronize round trip 18.3 us (20.9).

Not covered, as with the per-dispatch slot: a kernel of another process running on the same CUs at the same time
as ours.

## What is left

- Patch 156's kernels got a slot behind them, because the scan saw a MUBUF load and could not see the descriptor's
  MTYPE. With MTYPE_NC in `gcn4_rsrc` they cannot keep lines either: that build gives the same text with the fix
  off, at 40.33 tok/s for Gemma and 45.52 for the 35B, 1.8% and 3.5% above this patch. [b27.md](b27.md) takes it:
  patch 168 sets MTYPE_NC, and the scan proves the descriptor constant through the registers to every buffer load.
- Kernel arguments in VRAM (above).
- The remaining gap of about 3.2-3.5 us per dispatch is the command processor's own dispatch cost on this
  firmware. Fewer dispatches (fusions such as patches 163-166) are the other way to cut it.
