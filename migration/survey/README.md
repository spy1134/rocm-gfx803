# Source survey, 2026-11-29

One file per area: every patch of the 6.4.4 stack checked against the
sources of the target releases (ROCm 10.2 at tag `therock-10.2`, PyTorch
2.15.0, llama.cpp b12734, Ollama 0.40.19), with the file and line each
verdict rests on.

These are working notes. They come from reading source and from dry-run
apply checks. Nothing in them was built or run on a card, and statements
taken from other projects are marked as unverified. A verdict here is a
starting point for the phase that covers it in `../ROADMAP.md`, which
repeats the check on hardware.

Paths such as `src/`, `src-old/` and `schaka/` are relative to
`workspace/scratch/rocm10/` in the main working tree.
