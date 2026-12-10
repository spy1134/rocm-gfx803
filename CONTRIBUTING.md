# Contributing to rocm-gfx803

Thank you for helping keep Polaris cards useful. This page is the engineering rulebook of the repository: what a
change has to show before it goes in, how patches and documents are written, and how bugs on this hardware are
hunted. Read [`README.md`](README.md) for the layout and the results, and [`docs/STACK.md`](docs/STACK.md) for how
the images are built and run.

## Scope

`main` maintains one stack: ROCm 10.2 for gfx803, with its images (`Dockerfile`, `Dockerfile-ComfyUI`,
`Dockerfile-Ollama`), its patches (`patches/`) and the host tools in `tools/`. It builds with plain `docker build`
(or `./setup.sh`) from the repository root, has no CI, and is validated on a local gfx803 card. The earlier ROCm
6.4.4 stack lives on the `rocm-6.4.4` branch. Work on another ROCm version goes on its own branch, with its own patch
set: a patch that applies on two branches is not proof that it fixes both, so a fix is ported by copying the patch
and checking it again on the card there.

`docs/FINDINGS.md` holds the bugs and their fixes, `docs/OPTIMIZATION_TARGETS.md` the performance work,
`docs/migration/` the record of the move from 6.4.4 to 10.2, and `docs/history/` the investigations of the earlier
stack.

## What a change has to show

### It is built and checked on a real card

Every change builds locally and is checked on a gfx803 card before it is proposed. Say in the pull request which
card, which image, and what you ran; include the numbers. A patch that applies and compiles is not checked: the
common failure on this hardware is a silent wrong answer (`rocblas_status_success` with bad numbers, a kernel that
dispatches and returns garbage), so a change is checked against a CPU reference, not by "it runs".

### Fix at the source

Fix a gfx803 bug where it lives: the broken Tensile code generation, the broken MIOpen solver, the broken compiler
pass. Do not hide it with a retry loop, with a narrower input-shape rule that avoids the trigger, with a fallback to
a slower path picked without proof that the fast path is broken, or with a try/catch that swallows the failure. Some
bugs have no source fix: the code is upstream and nobody here controls it, or the hardware cannot do it. Say that in
plain words and stop; do not ship a workaround that looks like a fix.

[`patches/rocblas/tensile-gfx803-wgm-vgpr-clobber-10.2.patch`](patches/rocblas/tensile-gfx803-wgm-vgpr-clobber-10.2.patch)
is the model. Tensile's assembly GEMMs with a work-group mapping above 1 returned wrong tiles on gfx803. Rewriting
every solution to mapping 1 avoided the symptom, and also made fp64 2048 GEMMs 2-2.6x slower because the rewrite hit
the source kernels too. The patch instead finds the exact defect (on gfx8, which has no `s_mul_hi_u32`, the VALU
fallback of the magic-number division reuses the registers that hold the tile assignment) and fixes the register
allocation, so every solution stays correct at its own speed.

### Correctness first, at a stated price

A correctness fix that costs 5 to 10 percent of throughput is an expected trade. Beyond that, say so in the pull
request and discuss it before it goes in. Never trade correctness for speed without saying it out loud.

### Assume nothing is fixed upstream until you read the pinned source

AMD dropped gfx803 from ROCm in 6.0, so nothing here goes upstream to AMD's ROCm runtime, and a version bump fixes
nothing unless someone checks. A patch header that says "broken as of version X" is one moment in time. Before you
re-port a patch or investigate again, grep the pinned commit for the function or struct and read what is there now.
Both outcomes have happened: patches that became obsolete because the fix landed upstream, and code replaced by
something new whose behaviour on the same bug class was unknown until it was tested. When you only re-port a patch so
that it applies again, mark it in its header: `NOT YET RE-VERIFIED ON REAL HARDWARE`, and keep that line until
someone runs the original reproducer against the new binaries.

## Writing code comments

- **A comment says why, never what.** Write code clear enough to read on its own. Comment only what the code cannot
  show: why this bound, why this order, why something that looks like a workaround is correct here, what broke when
  the obvious approach was tried.
- **A comment is not commit history.** No "changed X to Y", "added for the Z fix", "removed unused W". `git log` and
  `git blame` do that job, and such a comment is wrong as soon as the next edit lands.
- **Never comment on something that is absent.** No "X is not installed here", "the Y workaround was removed". A
  reader cannot test a note about code that does not exist.
- **A comment explains the code next to it.** How a file relates to the whole pipeline belongs in `docs/STACK.md`,
  the README or a patch header, not above a function.

## Writing documents and patch headers

- **Describe the bug and the fix, never the debugging session.** A patch header or a document tells a reader with no
  memory of the work why the code exists and what the fix does. State what breaks without it ("without this patch the
  driver never frees VRAM until the process exits"); include the steps to reproduce when they help verify the fix.
  Do not write "initially this looked like X", "CORRECTION:", or a dated "later we found". Do not frame the text
  around one person's bug report; a report's URL can be a citation, never the spine of the explanation.
- **Rewrite wrong text in place.** When a document turns out wrong or incomplete, replace the wrong text so the
  document reads as one current explanation. Never leave the old account standing next to the new one; the history
  keeps every earlier version.
- **Numbers carry their configuration.** Every measurement says what was measured: card, image or patch set, model
  file and quantization, context, KV cache type, batch size, flags, and whether a desktop was running on the card.

## Patch conventions

- Each patch header states WHY before WHAT: how the bug shows, what causes it, and the measurements on the card. If
  you cannot write a convincing WHY, the investigation is not finished.
- Two apply styles exist on purpose. `git apply` for trees that are real git checkouts (MIOpen, PyTorch, llama.cpp
  through Ollama). `patch -p1` for source tarballs and sparse checkouts of monorepo subdirectories (CLR, the
  standalone Tensile clone), because `git apply --check` outside a git repository reports success and changes
  nothing. Match the style of the other patches in that directory.
- Every apply step checks that its patch landed: each `.sh` driver greps for a marker string and exits 1 when it is
  absent, and the Ollama build counts the markers listed in `patches/ollama/markers.tsv`. Never trust only the exit
  code of the patch tool.

## Hunting a bug on gfx803

These steps have worked many times here.

1. **Trace before you patch.** `MIOPEN_ENABLE_LOGGING_CMD=1 MIOPEN_LOG_LEVEL=6`, `rocprofv3` kernel traces and
   llama.cpp's own debug output show what really ran, not what the Dockerfile or the op name suggests.
2. **Isolate before you conclude.** When a bug shows through a whole stack (PyTorch to MIOpen to rocBLAS, or Ollama
   to llama.cpp to the compiler), test each layer alone. `MIOpenDriver <op> ... -V 1` compares MIOpen against its CPU
   reference with nothing above it; `test-backend-ops` does the same for ggml operators.
3. **Compare against another architecture before calling a bug gfx803-specific.** A failure that also happens on a
   newer GPU with the same source is an upstream bug; report it upstream with a reproducer rather than carrying a
   gfx803-only patch for it. A failure only on gfx803 with identical source is this repository's to fix.
4. **Turn patches off one at a time before crediting one.** When several patches could explain a symptom, build one
   variant per disabled patch and keep everything else the same.
5. **Make sure two versions are comparable before calling it a regression.** A newer release runs code paths the
   older one could not run at all; count something as "worked there, broken here" only when the older version ran
   the same path and got it right.

## Testing on the card

- Real-hardware checks need a real gfx803 card; another GPU will not do. If you have none, say so: a patch that only
  built and applied is not "verified on hardware". Questions that do not need the card: does the image build, does a
  patch apply against a pin, where does a bug live in the pinned source, is a bug generic (that needs a card of some
  kind, not necessarily this one).
- Containers need `--device=/dev/kfd --device=/dev/dri --group-add video` (`container-args.sh` sets them). Inside,
  `rocminfo` must list the card as a `KERNEL_DISPATCH` agent before anything else it reports can be trusted.
- If the card also drives your display, a GPU fault or a test that fills VRAM can freeze the desktop, and long
  single dispatches can starve the compositor into GPU resets. Cap the memory a test may use, stop at the first
  fault, and run long or risky tests with no desktop session on the card.
- Make sure you run the binary you think you are testing: a stale image or container is a common false lead.
- Device-side `printf` and `assert()` work only with the images' patched device library (`patches/device-libs/`);
  with a stock device library the kernel hangs in the hostcall. Any extra device-side write for debugging changes
  timing and can hide the race you are looking for.

## Commits

One topic per commit; the message says what changed and why, in plain words. Keep generated logs, models and
per-machine data out of the tree (`.gitignore` lists the usual places).
