# Build-system survey: moving the gfx803 image from ROCm 6.4.4 to ROCm 10.2

Scope: how the image is assembled (stages, overlay, package layout, base OS, Python,
ComfyUI pins, MIGraphX/ORT). Not covered here: the content of runtime, compiler, BLAS,
MIOpen, PyTorch and llama.cpp patches (see the sibling files in this directory).
Method: source reading of the shallow clones in `workspace/scratch/rocm10/src/`, plus
metadata fetched from Docker Hub's registry API (manifest and image config only, no layers),
AMD's apt index (https://stable.repo.amd.com/rocm/core/packages/ubuntu2604) and eight small
`.deb` files that I unpacked with `ar` + `tar` into the session scratchpad (never executed).
Nothing was run on a GPU, no docker command was run, no repo file or clone was changed.
"UNVERIFIED" marks anything I could not confirm because the image cannot be pulled.

## 0. What the base image is (facts)

- `rocm/dev-ubuntu-26.04:10.2.0-full`: manifest digest
  `sha256:818e7a795c091e5b5334bd309566b0b70d6ef274d8133d081a75a7fbc1100fab`, 9,486,660,189
  bytes compressed (= 8.83 GiB, which is the "8.8 GiB" in the task), pushed 2026-11-18
  (Docker Hub API, `/v2/repositories/rocm/dev-ubuntu-26.04/tags`). Layers: Ubuntu 26.04
  rock (42 MB), a few tiny ones, an 162 MB layer (apt deps), one 9.28 GB layer (the ROCm install).
  10.1.0-full is 8,870,485,114 bytes, 10.0.0-full 8,263,242,659.
  Pin by digest (our `BASE_IMAGE` ARG already does this: Dockerfile:74).
- It is NOT built from the old `ROCm/rocm-docker` Dockerfiles (none exist for 26.04 there). The
  image config (registry blob `sha256:8508f9be...`, history) shows it is built by AMD's
  "rocm-ai-docker-stack": TheRock's `dockerfiles/install_rocm_deps.sh` +
  `install_rocm_packages.sh` with `VERSION=10.2.0 AMDGPU_FAMILY=multi-arch
  RELEASE_TYPE=stable-staging INSTALL_METHOD=packages`, which apt-installs the meta packages
  `amdrocm10.2` and `amdrocm-core-sdk10.2` from
  `https://stable.repo.amd.com/rocm/core/packages/ubuntu2604 stable main`
  (TheRock/dockerfiles/install_rocm_packages.sh:455-461, `META_PACKAGES`). Env in the image:
  `ROCM_PATH=/opt/rocm`, `PATH=/opt/rocm/bin:...`. No `LD_LIBRARY_PATH`, and no
  `/etc/ld.so.conf.d` entry (none of the unpacked .debs ships a file under `/etc`).
- Source provenance is exact: the llvm package contains `share/therock/therock_manifest.json`
  with `the_rock_commit 9a27442c51d1857d642a0990bdd5de19a55226aa`, `rocm-libraries 8faffed0f9`,
  `rocm-systems 43fa692e56 (+1 patch)`, `llvm-project bdc35841c9`; `rocm_package_version
  10.2.0rc2`. These equal the HEADs of our shallow clones at tag `therock-10.2` (checked with
  `git rev-parse`), so our clones are the same sources the image binaries came from.
  AMDMIGraphX tag `rocm-10.2` = `92f34981c5fdf2bb6ced168404193b216aab8afe` (not part of the manifest).
  Caveat (UNVERIFIED): my .debs come from the public `stable` index (dated 2026-11-12); the image
  was built 2026-11-06 from a "stable-staging" repo. Both say 10.2.0-2 / rc2 content, so I treat them as equal.
- GPU targets in the image: `share/therock/dist_info.json`:
  `dist_amdgpu_targets = gfx1010;gfx1011;gfx1012;gfx1030-1036;gfx1100-1103;gfx1200;gfx1201;gfx1150-1153;
  gfx908;gfx90a;gfx942;gfx950;gfx1250`. No gfx803, and also no gfx900/gfx906/gfx90c.
  `grep -rn gfx803 TheRock` (cmake, json, py, txt, toml) returns nothing; TheRock's lowest target is
  gfx900 (`cmake/therock_amdgpu_targets.cmake:47`). So **every stock library in the image has no gfx803
  device code**, and building through TheRock itself is not an option without adding a target.
  The compiler still knows gfx803: `oclc_isa_version_803.bc` ships in the llvm package, and
  `llvm/lib/Target/AMDGPU/GCNProcessors.td` + `FeatureISAVersion8_0_3` are present in the
  `therock-10.2` llvm-project.

## 1. Install layout, resolution, and what it means for our overlay

### 1.1 Layout (from the .deb file lists + postinst + install script)

- All packages install under the versioned core directory `/opt/rocm/core-10.2/{bin,lib,include,libexec,share}`
  (every path in every unpacked deb begins `./opt/rocm/core-10.2/`). `amdrocm-core10.2`'s `postinst`
  (control.tar of `amdrocm-core10.2_10.2.0-2_amd64.deb`) registers `update-alternatives`:
  `/opt/rocm/core` and `/opt/rocm/core-10` -> `core-10.2`; `/opt/rocm/{bin,lib,include,llvm,amdgcn,libexec,share}`
  -> `/etc/alternatives/rocm-*` -> `/opt/rocm/core-10.2/*`. Design document:
  TheRock/docs/rfcs/RFC0009-OS-Packaging-Requirements.md:48-90. TheRock also has a fallback
  `ln -sfn core-10.2/<dir> /opt/rocm/<dir>` for bin lib include libexec share only
  (install_rocm_packages.sh:473-486).
  Schaka's 10.1 notes confirm the symlink form: "/opt/rocm/lib is a symlink to /etc/alternatives/rocm-lib and a COPY
  with a wildcard source does not follow a symlinked directory in the middle of the path. It silently matches
  zero files instead of failing" (schaka/docker/final.Dockerfile:22-26), and "cp refuses to merge a real
  directory over a destination that lstat()s as a symlink" (schaka/scripts/build/rocblas.sh:28-33).
  I could not look inside the real image: the exact symlink targets are UNVERIFIED but both paths lead to
  the same real directory, so **always address `/opt/rocm/core-10.2/...` in COPY/cp** (differs from 6.4.4, where
  `/opt/rocm` itself was a symlink to `/opt/rocm-6.4.4` and Dockerfile used `/opt/rocm/lib` everywhere).
- `core-10.2/llvm -> lib/llvm` and `core-10.2/amdgcn -> lib/llvm/amdgcn` are symlinks shipped in the llvm package, so
  `/opt/rocm/llvm` and `/opt/rocm/amdgcn` resolve. The real locations:
  - compiler: `core-10.2/lib/llvm/bin/clang-24` (197 KB driver stub; `clang`, `clang++` are symlinks to it;
    `amdclang*` -> `amdllvm`); `lib/llvm/bin/rocm.cfg` holds `--rocm-path='<CFGDIR>/../../..'`.
    **clang-24 is dynamically linked to `lib/llvm/lib/libLLVM.so.24.0git` (134 MB) and
    `libclang-cpp.so.24.0git` (90 MB)** (TheRock/compiler/pre_hook_amd-llvm.cmake:22-23
    `LLVM_BUILD_LLVM_DYLIB=ON`, `LLVM_LINK_LLVM_DYLIB=ON`, `LLVM_ENABLE_LIBCXX=ON`). Our 6.4.4 trick of copying one
    static `clang-19` binary (Dockerfile:1171, patches/llvm/build-llvm.sh) no longer works as is: the AMDGPU backend (where
    our four patches live) is inside libLLVM.so.
  - `hipcc` / `hipconfig` are now ELF binaries (`core-10.2/bin/hipcc`, 644 KB), not Perl.
  - device-libs bitcode: `core-10.2/lib/llvm/amdgcn/bitcode/{ockl,hip,oclc_isa_version_803,...}.bc`.
  - comgr: `core-10.2/lib/libamd_comgr.so.3.5.0` (SONAME `libamd_comgr.so.3`), built with
    `COMGR_STATIC_LLVM=ON` (statically links LLVM/Clang, hidden symbols; TheRock/compiler/CMakeLists.txt:238-246).
    comgr is NOT in the llvm package, it is in `amdrocm-runtime10.2`.
  - HIP/ROCR: `lib/libamdhip64.so.7.17.26434-0000000` (SONAME `.so.7`), `libhiprtc.so.7.17...`,
    `libhiprtc-builtins.so.7.17...`, `libhsa-runtime64.so.1.21.0`, `librocm_kpack.so.0.1.0`, `libhsa_hotswap_rocjitsu.so`.
  - math libs (host parts): `librocblas.so.5.8` (SONAME `.so.5`; 6.4.4 was `.so.4`), `libhipblas.so.3.8`,
    `libhipblaslt.so.1.5`, `liborigami.so.1.0`, `librocroller.so.1.0.0`, `libtensilelite-host.so.1.0`,
    `libMIOpen.so.1.0`, `librocsolver.so.0.13`, `libhipsolver.so.1.5`, `librocsparse.so.1.0`, `libhipsparse.so.4.8.0`,
    `librocrand.so.1.1`, `libhiprand.so.1.1`, `librocfft.so.0.1`, `libhipfft.so.0.1`, `libhipdnn_backend.so`.
    These file names (no `60404`-style patch suffix) equal what our own builds produce, so
    the 6.4.4 `rocblas_suffix` rename dance (Dockerfile:253-255, 6.4.4 stock link was `librocblas.so.4.4.60404`) is not needed.
  - headers for rocPRIM/hipCUB/rocThrust are in `amdrocm-ccl-dev10.2` (header-only, `include/{rocprim,hipcub,thrust...}`),
    HIP/HSA/kpack headers in `amdrocm-runtime-dev10.2`, rocm-cmake and `half.hpp` in `amdrocm-base10.2`
    (`share/rocmcmakebuildtools/cmake`, `include/half/half.hpp`), static LLVM/Clang libs + cmake configs in
    `amdrocm-llvm-dev10.2` (1.96 GiB installed). The `-full` image includes the `-dev` set (core-sdk meta package
    depends on `amdrocm-core-dev10.2-*`).
  - bundled third-party libs the AMD binaries link: `lib/rocm_sysdeps/lib/librocm_sysdeps_{drm,elf,dw,numa,...}.so`
    (`amdrocm-sysdeps10.2`). They are found by `$ORIGIN` RPATH, the RFC requires all packages to ship with `$ORIGIN` RPATH
    (RFC0009 lines 98-101).
- **Device code is split off ("kpack")**: for blas, solver, sparse, rand, fft, dnn the per-gfx packages contain
  `core-10.2/.kpack/<lib>_lib_<gfx>.kpack` files and the host `.so` has only a marker. Evidence:
  `amdrocm-blas10.2-gfx1100` contains `.kpack/blas_lib_gfx1100.kpack`; `amdrocm-solver10.2-gfx1100`
  `.kpack/solver_lib_gfx1100.kpack`, `amdrocm-sparse10.2-...`, `amdrocm-rand10.2-...` likewise;
  TheRock/core/CMakeLists.txt:305 builds CLR with `-DROCM_KPACK_ENABLED=ON`. Tensile code objects of rocBLAS are still
  plain files: `core-10.2/lib/rocblas/library/Kernels.so-000-gfx1100.hsaco`, `TensileLibrary_*_gfx1100.dat/.hsaco`
  (same for hipBLASLt under `lib/hipblaslt/library/gfx1100/`). Consequences:
  1. our rocBLAS overlay can still be "host lib + `lib/rocblas/library/*gfx803*` files";
  2. the 6.4.4 failure mode ("stock rocSOLVER/rocSPARSE have no gfx803 code object, launches are dropped
     silently") now applies to **every** library whose device code is in `.kpack` files (rocBLAS, rocSOLVER, rocSPARSE,
     rocRAND, rocFFT, MIOpen precompiled parts) because no `*_gfx803.kpack` exists. See 2.2 for rocRAND/rocFFT, which are new
     rebuild candidates;
  3. our patched CLR must understand (or at least not break on) kpack-marked stock libraries that stay in the image
     (hipBLASLt, hipSPARSELt, RCCL, CK, hipTensor...). CLR has `option(ROCM_KPACK_ENABLED ... OFF)` and
     `find_package(rocm-kpack REQUIRED)` when ON (rocm-systems/projects/clr/hipamd/src/CMakeLists.txt:181-186). TheRock turns it
     ON. **Build our CLR with `-DROCM_KPACK_ENABLED=ON`** (the image has `librocm_kpack.so.0.1.0` and
     `include/rocm_kpack`; the cmake package for it is UNVERIFIED, the source is `rocm-systems/shared/kpack`,
     needs msgpack-cxx + zstd) or confirm on the card that a kpack-less CLR still loads torch (UNVERIFIED).

### 1.2 Does Schaka's "ldconfig silently reverting the patched libs" apply?

Schaka MIGRATION_NOTES.md:490-521: stock `libamdhip64.so.7.x-0000000` / `libhiprtc` / `libhiprtc-builtins` sit in the same
directory as CLR's `make install` output (`...-<commit>`); they share a SONAME; `ldconfig`'s version comparison
prefers the stock `-0000000` over `-<commit>`, so a plain `ldconfig` flips the SONAME symlink back to stock.
**It applies to us, in the same three families, and the 10.2 image still has the `-0000000` stock names**
(`libamdhip64.so.7.17.26434-0000000`, from the runtime deb list). The same mechanism can bite any overlaid library
whose build produces a file name different from the stock one in the same directory. Our case by library:

| library | stock file name in 10.2 | our build's name | risk |
|---|---|---|---|
| libamdhip64 / libhiprtc / libhiprtc-builtins | `.so.7.17.26434-0000000` | `.so.7.17.<patch>-<build-id>`; `-0000000` only when no git id is supplied (rocr-clr.sh in Schaka: "a commit hash under CI, the literal -0000000 on a machine that supplies none") | high. Delete the stock family files, keep exactly one real file per family, verify the *resolved* file for a patch marker string (Schaka's final-rocm.sh:19-36 does this and then greps the resolved file for a patch marker; 6.4.4 had no duplicate-name problem because stock and ours differed in name only by the dir-level symlink, so the current Dockerfile has no such step) |
| libhsa-runtime64 | `.so.1.21.0` | `SO_VERSION_STRING` from the source tree, normally the same | low if identical, but check by name; if different, delete stock |
| libamd_comgr | `.so.3.5.0` | LLVM-side version | check name; delete stock when different |
| librocblas `.so.5.8`, libMIOpen `.so.1.0`, librocsolver `.so.0.13`, librocsparse `.so.1.0` | same | same (versions come from CMake `VERSION_STRING` / SOVERSION: rocblas "5.8.0" at projects/rocblas/CMakeLists.txt:~78, rocsparse "5.1.0" soversion "1.0" :232-233) | none if names are equal (plain overwrite). Verify with `readlink -f` + size/marker anyway |

Rules for the new final stage: (a) COPY into `/opt/rocm/core-10.2/lib/` explicitly; (b) after the copies, remove every
other regular file of the three HIP families (and any name mismatch above) *before* `ldconfig`; (c) write
`/etc/ld.so.conf.d/rocm.conf` (the image has none; the 6.4.4 Dockerfile did the same at line 1075-ish) and run `ldconfig`;
(d) verify against the resolved file: marker strings for the patches (CLR cache-invalidate marker, ROCR doorbell marker),
`objcopy -O binary --only-section=.hip_fatbin` size check as in Dockerfile:300-307, and a `readelf -d` SONAME/NEEDED
diff against the stock file (Dockerfile build-llvm.sh already does this for comgr). Search order is not only ldconfig:
libs also have `$ORIGIN` RPATH/RUNPATH, so a copy that is only in the cache but shadowed by a sibling file
of the same SONAME in the same directory is the failure to test for.

### 1.3 Each `COPY --from=*-export` in our final stage (Dockerfile:1050-1184) and where it must land

| old (6.4.4) | what it carried | new destination / change |
|---|---|---|
| `COPY --from=migraphx-export /opt/rocm /opt/rocm` (1052) | whole tree of the builder chain: stock + rocBLAS + MIGraphX (+ MIOpen copy) | Do not copy whole trees: the 10.2 install tree is up to 21.9 GiB installed (sum of `Installed-Size` of all 425 `10.2` packages in the index; the image is a subset; UNVERIFIED), every `COPY --from=<builder> /opt/rocm` (also at Dockerfile:481, 600, 632, 800, 931) would write a new multi-GiB layer. Export only deltas from `FROM scratch` stages (the rocsolver/rocsparse/clr/llvm exports already do this) and COPY them to `/opt/rocm/core-10.2/` |
| (inside the above) rocBLAS | `lib/librocblas.so.4.4.60404`, `lib/rocblas/library/*gfx803*` | `/opt/rocm/core-10.2/lib/librocblas.so.5.8` + `/opt/rocm/core-10.2/lib/rocblas/library/*gfx803*` (Tensile `.dat/.hsaco`; rocBLAS 10.2 still installs them as files, see 1.1) |
| `COPY --from=miopen-export /opt/rocm/lib/libMIOpen.so.1.0.* /opt/rocm/lib/` (1064) | `libMIOpen.so.1.0.60404` | `/opt/rocm/core-10.2/lib/libMIOpen.so.1.0` (wildcard no longer needed; a wildcard through `/opt/rocm/lib` silently matches nothing) |
| `COPY --from=rocsolver-export /librocsolver.so.0.4.* /opt/rocm/lib/` (1068) | | `/opt/rocm/core-10.2/lib/librocsolver.so.0.13` (SONAME `.so.0` unchanged) |
| `COPY --from=rocsparse-export /librocsparse.so.1.0.* /opt/rocm/lib/` (1071) | | `/opt/rocm/core-10.2/lib/librocsparse.so.1.0` |
| `COPY --from=clr-export /libamdhip64.so.6.* /opt/rocm/lib/` (1075) | one file; libhiprtc* stayed stock | `.so.6` -> `.so.7`. Three families (amdhip64, hiprtc, hiprtc-builtins) must come from the same build and the stock twins must be deleted (1.2). Add `libhsa-runtime64.so.1.21.0` from a new `rocr-export`: 6.4.4 used stock ROCR, 10.2 needs the doorbell rebuild (Dockerfile:9-13 header comment, and the ROCm 7+ DoorbellType rejection in Schaka rocm7.14/Dockerfile:5-12). Keep `-DROCM_KPACK_ENABLED=ON` (1.1) |
| `COPY --from=devlibs-export /ockl.bc /opt/rocm/amdgcn/bitcode/ockl.bc` (1079) | patched `ockl.bc` | real path is `/opt/rocm/core-10.2/lib/llvm/amdgcn/bitcode/ockl.bc`. `/opt/rocm/amdgcn` still resolves (alternatives + `core-10.2/amdgcn -> lib/llvm/amdgcn`) so the old path would work, but use the real one. Which path clang-24's driver consults first (`<rocm>/amdgcn/bitcode` or `lib/llvm/amdgcn/bitcode`) is UNVERIFIED: verify with a device-only compile probe (no GPU) |
| `COPY runtime/python/ /opt/rocm/lib/` (1163) + `ENV PYTHONPATH=/opt/rocm/lib` | sitecustomize workarounds | copy to a path that is not a symlink, e.g. `/opt/gfx803/python` and point PYTHONPATH there; copying into the `/opt/rocm/lib` symlink is fragile and puts our files into AMD's lib dir |
| `COPY --from=llvm-export /clang-19 /opt/rocm/lib/llvm/bin/clang-19` and `/libamd_comgr.so.3.0.60404` (1171-1172) | single static compiler + comgr | becomes `libLLVM.so.24.0git` (+ `libclang-cpp.so.24.0git`, `clang-24` if the frontend/driver is patched) in `/opt/rocm/core-10.2/lib/llvm/lib/` and `libamd_comgr.so.3.5.0` in `/opt/rocm/core-10.2/lib/`. A libLLVM swap needs the same build flags as TheRock's amd-llvm (libc++ in LLVM, `LLVM_ENABLE_PER_TARGET_RUNTIME_DIR`, `CLANG_DEFAULT_{LINKER=lld,RTLIB=compiler-rt,UNWINDLIB=libgcc}`, `CLANG_ENABLE_AMDCLANG=ON`, TheRock/compiler/CMakeLists.txt:121-160) so the stock clang-24, lld, amdllvm still load it. See 2.3 |
| `COPY --from=sgemm-shim-builder .../libgfx803_sgemm_shim_batched.so /opt/rocm/lib/` + `ENV LD_PRELOAD=/opt/rocm/lib/...` (1183-1184) | shim | `/opt/rocm/core-10.2/lib/` or a gfx803-owned dir; `LD_PRELOAD` path may keep using the `/opt/rocm/lib` symlink |
| `/etc/ld.so.conf.d/rocm.conf` + `ldconfig` (1075-1076) | | still needed (image ships none) and now after the stock-twin deletion (1.2) |
| apt in final stage: `libprotobuf-dev libopenblas0 libomp5 ffmpeg libsndfile1 locales libdw1` (1086) | | `libdw1` -> `libdw1t64`; add `libdrm2 libdrm-amdgpu1 libnuma1 libelf1t64`-style runtime libs for the libraries we link against Ubuntu's libs instead of AMD's bundled `rocm_sysdeps` (Schaka final.Dockerfile:47-55 hit this: every library built there links `libdrm.so.2` / `libdrm_amdgpu.so.1`) |

Other paths in the repo that hardcode the old layout and need a pass: `Dockerfile-Ollama` lines 21, 113-115, 247-249
(`/opt/rocm-6.4.4/lib`, `/opt/rocm/llvm/bin/clang`: the latter still resolves through `core-10.2/llvm -> lib/llvm`), `verify.py:98,108`
(`/opt/rocm/lib/rocblas/library`: fine through the symlink), `tools/imgvalidate.sh:65-75`, `tools/correctness-suite/build.sh`,
`patches/clr/build-clr.sh:39-61`, `patches/rocsparse/build-rocsparse.sh`, `tools/gfx803-wave-debug/repro-and-capture.sh:8-9`
(mounts `libhsa-runtime64.so.1.21.0` and `libamdhip64.so.7.14.60850-0000000` over `/opt/rocm/lib/...` files; in 10.2
the HIP file name is `.7.17.26434-0000000`).

## 2. Per-stage clone commands and build-option changes

Version scheme changed: per-component `rocm-6.4.4` tags are gone. ROCm monorepos carry tag `therock-10.2`; MIGraphX tag `rocm-10.2`;
`ROCM_VERSION=6.4.4` as one ARG used to derive `rocm-${ROCM_VERSION}` is replaced by several refs. Suggested ARGs (SHAs verified in the clones):

```
ARG BASE_IMAGE=rocm/dev-ubuntu-26.04:10.2.0-full@sha256:818e7a795c091e5b5334bd309566b0b70d6ef274d8133d081a75a7fbc1100fab
ARG ROCM_CORE=core-10.2
ARG ROCM_LIBRARIES_REF=therock-10.2   # 8faffed0f978198ccf6fcfbd57e8db6afc83f35f
ARG ROCM_SYSTEMS_REF=therock-10.2     # 43fa692e568e65a1fb84f2d1c74415b042839f10
ARG LLVM_REF=therock-10.2             # bdc35841c97ff51400273b91d7bc05c96e19c2d9 (github.com/ROCm/llvm-project)
ARG MIGRAPHX_REF=rocm-10.2            # 92f34981c5fdf2bb6ced168404193b216aab8afe
```

Clone helper: use Schaka's `scripts/clone-sparse.sh` pattern (blobless, `sparse-checkout --cone`, then `checkout <ref>`;
`git clone --depth 1 --branch <tag>` of the monorepos is too big: working trees are 10 GB for rocm-libraries, 2.8 GB for llvm-project, 0.8 GB for rocm-systems,
because rocblas alone is 1.2 GB and MIOpen 0.54 GB). Pin by SHA, not by tag, in the final form.

### 2.1 Libraries

| stage | old clone (6.4.4) | new clone | build-option changes visible in sources |
|---|---|---|---|
| rocblas | `ROCm/rocBLAS` `--branch rocm-6.4.4` | `ROCm/rocm-libraries`, sparse `cmake shared projects/rocblas` at `therock-10.2` (rocBLAS CMake reaches into `shared/tensile` via `ROCBLAS_TENSILE_DIR=../../shared/tensile`, projects/rocblas/CMakeLists.txt:213, and into the root `cmake/`) | version 5.8.0 (`CMakeLists.txt:~78`), SOVERSION 5. `TARGET_LIST_ROCM_10.2` (line 93) has no gfx803, but only the `GPU_TARGETS=all` default and `rocm_check_target_ids` apply: an explicit `-a gfx803` is accepted (lines 130-155; the fatal error is only "unsupported by compiler"). Monorepo Tensile still maps `gfx803 -> r9nano` (shared/tensile/Tensile/Common.py:405) and lists gfx803 in `next-cmake/cmake/TensileSupportedArchitectures.cmake:33`; Logic dir `library/src/blas3/Tensile/Logic/asm_full/r9nano/` has 8 yaml files (still there, wgm-miscompute patch input). `--no_hipblaslt` still exists (`rmake.py:133`). `rmake.py -i -a gfx803` keeps working; the `rocblas-install` path is still relative (re-check). `libmsgpack-cxx-dev` is enough: Tensile prefers `find_package(msgpack-cxx CONFIG)` (shared/tensile/Tensile/Source/lib/CMakeLists.txt:95); Schaka's `msgpackc-cxx` symlink workaround is likely unneeded (UNVERIFIED). rocBLAS now also links liborigami/rocroller via hipBLASLt support: with `--no_hipblaslt` check what is still required (UNVERIFIED) |
| miopen | `ROCm/MIOpen` `rocm-6.4.4` | `rocm-libraries` sparse `cmake shared projects/miopen` (Schaka also adds `shared`) | `ALL_GPU_DATABASES gfx900 gfx906 ... gfx1201` (CMakeLists.txt:783) has no gfx803 (so gfx803 has no tuning DB; same situation as 6.4.4). The Polaris name map to gfx803 is still in `src/target_properties.cpp:41-50` (Ellesmere/Baffin/Polaris10/Polaris11 -> gfx803). `find_package(rocrand REQUIRED)` (line 684) and `find_package(hip REQUIRED PATHS /opt/rocm)`; new options: `MIOPEN_USE_HIPCONV` (Schaka passes Off), composable_kernel/rocMLIR/hipBLASLt Off as before. Schaka notes `-Wno-error=#warnings` with amdclang++ + GCC 15 libstdc++. `requirements.txt` now has no rocMLIR/CK lines except `../composablekernel/ -DCMAKE_BUILD_TYPE=Release #composable_kernel` (our `grep -v "composable_kernel\|rocMLIR"` still removes it). `CMAKE_POLICY_VERSION_MINIMUM=3.5` needed for `install_deps.cmake` (CMake 4.x) |
| rocsolver | `ROCm/rocSOLVER` | `rocm-libraries` sparse `cmake shared projects/rocsolver` | default `GPU_TARGETS` list has no gfx803 (CMakeLists.txt:180-200 `MISC_TARGETS`); explicit `-DAMDGPU_TARGETS=gfx803` still deprecated-accepted (line 175). `find_package(fmt REQUIRED)` (82); Ubuntu 26.04 has `libfmt-dev 10.1.1`. `BUILD_WITH_SPARSE` defaults ON unless disabled; we keep OFF as before. `BUILD_OFFLOAD_COMPRESS` still there |
| rocsparse | `ROCm/rocSPARSE` | `rocm-libraries` sparse `cmake shared projects/rocsparse` | **gfx803 is still in rocSPARSE's own default list** (`CMakeLists.txt:188,197,202`); only TheRock's dist list excludes it. `find_package(rocprim)` comes from image headers (`amdrocm-ccl-dev10.2`). SOVERSION 1.0 |
| (new) rocrand + hiprand | stock was fine on 6.4.4 | `rocm-libraries` `projects/rocrand projects/hiprand` | defaults still include gfx803 (rocrand/CMakeLists.txt:139, hiprand/CMakeLists.txt:146) but the image's rocRAND is kpack-only without gfx803 (see 1.1). Is it reached? `find_package(rocrand/hiprand REQUIRED)` in LoadHIP.cmake:339-340 means torch links hiprand; whether any ComfyUI/LoRA path calls host rocRAND (vs. header-only Philox in PyTorch) is UNVERIFIED -> sweep once on the card, rebuild if a launch silently drops |
| (new) rocfft + hipfft | stock | `projects/rocfft projects/hipfft` | `DEFAULT_GPUS` includes gfx803 (rocfft/CMakeLists.txt:130, hipfft/CMakeLists.txt:80); image has no gfx803 fft code. torch.fft only; low priority for SDXL/LoRA, relevant for TTS (UNVERIFIED) |
| rocprim/hipcub/rocthrust | headers from base | unchanged: header-only from the image (`amdrocm-ccl-dev10.2`; sources now under `projects/hipccl/hipccl2` and `hipccl3` as well as `projects/rocprim`) | the PyTorch rocPRIM-namespace patch (known) must be re-checked against these header trees |
| hipBLASLt, CK, rocMLIR | off | off | unchanged; CK (2.35 GiB, `amdrocm-ck10.2`) and hipBLASLt stay in the image unused. `TORCH_BLAS_PREFER_HIPBLASLT=0` still required: `find_package(hipblaslt REQUIRED)` (LoadHIP.cmake:361) |

### 2.2 Runtime and compiler

| stage | old clone | new clone | changes |
|---|---|---|---|
| (new) rocr-builder | none (stock 6.4.4 ROCR) | `ROCm/rocm-systems` sparse `projects/rocr-runtime` (+ `shared` only if kpack is built here) | top-level `projects/rocr-runtime/CMakeLists.txt` (cmake_minimum 3.25; libhsakmt and `runtime/hsa-runtime` in one tree), `-DCMAKE_INSTALL_PREFIX=/opt/rocm/core-10.2`. Needs `libelf-dev libdrm-dev libnuma-dev`, `rocprofiler-register` optional (found in the image). TheRock builds it with `-DBUILD_SHARED_LIBS=ON` and bundled sysdeps; building against Ubuntu's libs works (Schaka rocr-clr.sh, 10.1) but then the final image needs those runtime libs (1.3). TheRock carries one patch for rocm-systems (`patches/amd-mainline/rocm-systems/0001-rocr-honor-build-time-hotswap-default.patch`, sets `HSA_HOTSWAP_DEFAULT_ON`): without it hotswap is opt-in, which is what we want. The ROCR source also has to take our doorbell patches (other survey files) |
| clr-builder | `ROCm/clr` + `ROCm/hip` `rocm-6.4.4` | `rocm-systems` sparse `projects/clr projects/hip` (CLR + HIP common) at `therock-10.2` | `-DHIP_COMMON_DIR=<rocm-systems>/projects/hip -DCLR_BUILD_HIP=ON -DCLR_BUILD_OCL=OFF -DHIP_PLATFORM=amd`, `-DROCM_KPACK_ENABLED=ON` (above), `-DUSE_NEW_HOSTCALL_IMPL=<TheRock flag>` (core/CMakeLists.txt:301-306: hostcall implementation selector; device printf/assert depend on hostcall and our ockl patch, so match it to the image: UNVERIFIED which value TheRock passes by default, see `THEROCK_USE_NEW_HOSTCALL_IMPL` in FLAGS.cmake). `rocm-llvm-dev` no longer exists as an apt package, drop it (compiler comes from the image). Output naming `libamdhip64.so.7.17.26434-0000000` (1.2). `hipamd` also embeds PCH/hiprtc builtins bound to the compiler version (`__HIP_ENABLE_PCH`, hipamd/src/CMakeLists.txt:190+): rebuilding CLR against the stock clang-24 is consistent; rebuilding against a patched libLLVM needs the same headers |
| devlibs-builder | `llvm-project` `rocm-6.4.4` sparse `amd/device-libs` | `ROCm/llvm-project` at `therock-10.2`, sparse `amd/device-libs` (3.6 MB) | now an external project of amd-llvm (`LLVM_EXTERNAL_ROCM_DEVICE_LIBS_SOURCE_DIR`, pre_hook_amd-llvm.cmake:111-113). comgr has the device libs embedded (our 6.4.4 comgr rebuild already carries the patched ockl; keep that) |
| llvm-builder | `llvm-project` sparse `llvm clang lld cmake third-party amd/device-libs amd/comgr`, one in-tree configure with `LLVM_EXTERNAL_PROJECTS=device-libs;comgr`, copy `clang-19` + `libamd_comgr.so.3.0.<ver>` | same repo/tag, sparse `llvm clang lld cmake third-party amd/device-libs amd/comgr` (+ `compiler-rt`, `libcxx*`, `runtimes` if libc++ is used; `flang`, `openmp`, `offload` can stay out) | structural change (see 1.1): **two builds**: (1) amd-llvm with `LLVM_BUILD_LLVM_DYLIB=ON LLVM_LINK_LLVM_DYLIB=ON LLVM_ENABLE_LIBCXX=ON LLVM_TARGETS_TO_BUILD="AMDGPU;Native;SPIRV"` + CLANG_DEFAULT_* options above; (2) comgr built as a *client* of the installed LLVM/Clang/LLD cmake packages with `-DCOMGR_STATIC_LLVM=ON -DLLVM_ENABLE_SYMBOL_VERSIONING=ON -DLLVM_VERSION_SUFFIX=-rocm10` (compiler/CMakeLists.txt:238-246). The image already has LLVM static libs + cmake configs in `amdrocm-llvm-dev10.2`, but our patches live in LLVM, so comgr must be linked against our patched LLVM build. LLVM_FORCE_VC_* pinning in build-llvm.sh (`LLVM_COMMIT=d366fa84...`) is replaced by `bdc35841c9...` + the `-rocm10` suffix from the manifest. Identical-features check (`clang --version`, `-print-targets`, comgr SONAME/NEEDED/exports) stays valid but the artifacts to compare are libLLVM.so + clang-24 + comgr. `LLVM_ENABLE_PROJECTS` in TheRock is `clang;lld;clang-tools-extra;flang` and runtimes `compiler-rt;libunwind;libcxx;libcxxabi;openmp;offload` on Linux, SPIRV target + spirv-llvm-translator (comgr SPIR-V is currently `COMGR_DISABLE_SPIRV=ON` in our build) |

### 2.3 Frameworks

| stage | old | new | changes |
|---|---|---|---|
| pytorch | `ROCm/pytorch` @ `d618db8` (release/2.8), vision v0.23.0, audio v2.8.0 | TheRock's `external-builds/pytorch/README.md:80` says 2.15 uses the downstream fork: `ROCm/pytorch` `release/2.15` (branch head `6803ed141eb8` today), `related_commits` lists `ROCm/vision release/0.29.2 e42907033b...`, `ROCm/audio release/2.11.1 5a0073f948...`. My clones are upstream `pytorch/pytorch v2.15.0` (31a77fc9c0), `vision v0.29.2`, `audio v2.11.1`: for the roadmap choose fork vs upstream deliberately (the fork carries the ROCm fixes, as the Dockerfile:99-103 comment argues) | `cmake/public/LoadHIP.cmake`: REQUIRED packages now include `hipblaslt`, `hsa-runtime64`, and **`hipfile` and `amd_smi` (lines 366-371, when ROCM_VERSION_DEV >= 7.14)**; both ship in the image (`amdrocm-hipfile10.2`, `amdrocm-amdsmi10.2`). `requires-python >=3.11`, classifiers 3.11-3.15 (pyproject.toml:350,435-439). `PYTORCH_ROCM_ARCH=gfx803` accepted: no arch whitelist in `cmake/public/utils.cmake:276-290`. Keep `USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0` (aotriton has no gfx8: `cmake/External/aotriton.cmake:163-172,297` iterates PYTORCH_ROCM_ARCH). `USE_DISTRIBUTED=0` keeps RCCL out (rccl is optional in LoadHIP.cmake:364). Dockerfile:867 `COPY --from=llvm-export /clang-19` must become the libLLVM swap (or a patched toolchain for the build only) |
| migraphx | `ROCm/AMDMIGraphX` `rocm-6.4.4` | `rocm-10.2` tag (git clone `--branch rocm-10.2 --depth 1`; note the tag has only two version components) | see section 5. `rocm-cmake` from the image (no source build needed any more), rbuild still pulls abseil, protobuf v30, nlohmann/json, pybind11, msgpack-c, sqlite3 from GitHub (requirements.txt) |
| ort | `microsoft/onnxruntime` `v1.22.2` | `ROCm/onnxruntime` branch/tag `rel-1.31.1` (see section 5) | `--use_rocm` gone; `--use_migraphx --migraphx_home` only |
| sgemm-shim | n/a | unchanged source | `hipcc -I/opt/rocm/include -L/opt/rocm/lib -lrocblas`: librocblas SONAME is now `.so.5`, `rocblas_gemm_ex` etc. API check against `rocblas.h` of 5.8 not done here (BLAS survey) |

## 3. Ubuntu 26.04 consequences (verified against http://archive.ubuntu.com/ubuntu/dists/resolute/{main,universe}/binary-amd64/Packages.xz, fetched 2026-11-29)

- Python 3.14.3 (`python3`, `python3-dev`, `python3-venv`(universe), `python3-pip` 25.1.1). There is **no `python3.12`/`python3.13` package** in resolute: any older interpreter must come from uv/pyenv or a source build (Schaka: `uv python install 3.12` in `docker/python-base.Dockerfile`, with the reason "numpy and onnx dependency resolution needs 3.12. Several tools in this build also break outright on 3.14"; I did not reproduce that claim). PEP 668: Python 3.14 in Debian/Ubuntu is still externally managed, keep `PIP_BREAK_SYSTEM_PACKAGES=1` in throwaway build stages and the venv in the final stage (our design already does).
- GCC 15.2 (`gcc`, `g++`, `gfortran` 4:15.2.0; `gcc-14` is in universe), CMake 4.2.3 (`cmake` in main), Ninja 1.13.2, git 2.53, ccache 4.12.3 (universe), libomp-dev 21.1.6, ffmpeg 8.0.1 (libav* 7:8.0.1; torchaudio's ffmpeg extension was written against older majors, UNVERIFIED), Boost 1.90, protobuf 3.21.12 (system; ORT vendors its own), glibc 2.43.
  - CMake 4 hard-errors on `cmake_minimum_required < 3.5`. Set `ENV CMAKE_POLICY_VERSION_MINIMUM=3.5` in the base stage (Schaka python-base.Dockerfile does; our Dockerfile already passes it for ORT only). `install_deps.cmake`/rbuild dependency builds are where it bites.
  - GCC 15 breaks sources that forget `<cstdint>`: TheRock carries such patches for elfio, yaml-cpp, gmp (`TheRock/patches/third-party/*`). Host code of torch/ORT/ROCR is built by the system gcc (device code by clang), so expect a few include fixes (UNVERIFIED which).
- Renamed or missing packages from our `apt-get install` lines (Dockerfile:149, 158-160, 333-336, 485, 510-513, 536, 567-569, 602-604, 644-646, 802-806, 933-935, 1086-1087):
  - `rocm-llvm-dev`, `rocm-cmake`(exists in universe, 7.1.1, not needed), `half` (does not exist; `libhalf-dev` is in universe; the image already has `include/half/half.hpp`): drop `rocm-llvm-dev` and `half`.
  - `libboost-system-dev`: not a real package in the index, it is `Provides:` of `libboost-dev` (apt resolves it); `libboost-filesystem-dev` exists.
  - `libmsgpack-dev` -> depends on `libmsgpack-c-dev` (C bindings); the C++ bindings are `libmsgpack-cxx-dev` 7.0.0. Use the latter.
  - `libdw1` -> `libdw1t64`. `libomp5` exists (22.1.2) while `libomp-dev` is 21.1.6: pick the runtime that matches the compiler used for torch (UNVERIFIED which libomp torch links).
  - Present with the same names: `ninja-build ccache pkg-config xxd perl libnuma-dev libdrm-dev libelf-dev libgl1-mesa-dev libx11-dev mesa-common-dev zlib1g-dev libzstd-dev zstd libfmt-dev libsqlite3-dev libbz2-dev lbzip2 libopenblas-dev libopenblas0 libsndfile1(-dev) python3-pybind11(3.0.1) libprotobuf-dev protobuf-compiler python3-yaml python3-joblib wget locales`.
  - `python3-pybind11` 3.0.1: pybind11 3.x is not API compatible with 2.x in places; MIGraphX builds its own pinned pybind11 via rbuild, so only the apt line is moot.
- The base image has no `universe` problem on 26.04 (Schaka's stages apt-install universe-only packages `ccache`, `ninja-build`, `python3-venv` on the 10.1 image; UNVERIFIED for 10.2 but same build pipeline). The 6.4.4 comment about no `universe` component (Dockerfile:162-165) no longer applies.
- `hipcc`: ELF binary now, flags/`--offload-arch=gfx803` usage in `hipcc -O2 -fPIC -shared ... sgemm_shim.cpp` unchanged in form.
- apt can reach `stable.repo.amd.com` (source list is left in the image; lists were deleted), so missing AMD runtime packages can be `apt-get install`ed in our stages instead of copying (not needed so far).

## 4. PyTorch 2.15 vs Python, and the ComfyUI image

- PyTorch 2.15 (`pytorch/pytorch v2.15.0`): `requires-python = ">=3.11"` (pyproject.toml:350); classifiers 3.11, 3.12, 3.13, 3.14, 3.15 (435-439). So Ubuntu's 3.14 is inside the supported range and 3.12 is too. TheRock's own docs: "supported Python version (3.11+)" (external-builds/pytorch/README.md:112). Not verified: that a gfx803 source build runs on 3.14, and which Python the ORT build (pybind11, wheel packaging) supports.
- Python choice drives all wheels (torch, torchvision, torchaudio, ORT, onnx, numpy, sam2) so decide once. Wheel availability on PyPI today (2026-11-29, `pypi.org/pypi/<name>/json`): numpy 2.5.5 (cp312-cp315), scipy 1.18.1 (cp312-cp315), onnx 1.23.2 (cp310-cp314), ml_dtypes 0.7.0 (cp310-cp315), Pillow 13.0.0 (cp311-cp315), sentencepiece 0.2.3 (cp310-cp315), av 19.0.2 (cp312, cp314 + sdist), tokenizers 0.23.3 (cp310 abi3, cp314), safetensors 0.8.0 (cp310 abi3), comfy-kitchen / comfy-aimdo (cp312-abi3 / cp39-abi3 + `py3-none-any`), opencv-python 5.1.0.95 (cp37-abi3; our pin 4.10.0.84 is abi3 too), onnxruntime 1.32.0 on PyPI (not relevant, we build our own). So 3.12 and 3.14 both have wheels for the ComfyUI requirement set I checked; the pins `onnx==1.23.1` and `ml_dtypes==0.6.0` in Dockerfile:1103-ish exist for 3.12 (cp314 availability of exactly those versions UNVERIFIED; bump if needed).
- ComfyUI pins (Dockerfile-ComfyUI:12-19) versus current heads (`git ls-remote`, 2026-11-29; commit dates only where the API answered):

| repo | pin | head | note |
|---|---|---|---|
| ComfyUI | `65787d668397` | `77a66bf38375` | `requirements.txt` diff pin->head: only frontend 1.53.10 -> 1.59.15, workflow-templates 0.11.74 -> 0.11.121, embedded-docs 0.5.13 -> 0.5.17, comfy-kitchen 0.2.36 -> 0.2.42, comfy-aimdo 0.5.5 -> 0.6.0, av >=17.0.0 -> >=17.1.0, Pillow >=10.1.0. torch/torchvision/numpy are unpinned, so the pin installs on any torch 2.15 + Python 3.12-3.14 with wheels as above. Whether ComfyUI's own python-version note (README) warns about 3.14: UNVERIFIED |
| ComfyUI-Manager | `2a6cb164309d` | `055b9cd9b69a` | not compared |
| ComfyUI-GGUF (leejet) | `373048b8403a` | `ff8d48666758` | not compared |
| ComfyUI_essentials | `9d9f4bedfc9f` | `9d9f4bedfc9f` | up to date |
| ComfyUI-Impact-Pack | `429d0159ad42` | `2a35026a03cf` | not compared |
| ComfyUI-Impact-Subpack | `50c7b71a6a22` | `b4bf952cde06` | not compared |
| sam2 | `2b90b9f5ceec` | `2b90b9f5ceec` | up to date; built `--no-build-isolation` against the image's torch, will compile against torch 2.15 on gfx803 (C++/CUDA extension skipped or built? UNVERIFIED) |
| sd-scripts | `690ea7f96c23` (2026-09-24) | `88ff6b5391e8` (2026-11-23) | `requirements.txt` pin vs head identical (empty diff): `accelerate==1.15.0 transformers==5.17.0 diffusers[torch]==0.40.0 huggingface-hub==1.32.0 safetensors==0.8.0 opencv-python==4.10.0.84 ...`; the Dockerfile strips `bitsandbytes` and re-pins opencv |

  Conclusion: the pinned commits are likely to install and run on the new base without new pins (all requirements are loose or
  have abi3/cp312+ wheels), so the first build can keep the pins and defer bumps; what can break is torch-side behaviour
  (transformers 5.x with torch 2.15, custom-node code on Python 3.14), not the pip resolution. `pip check || true` stays.
- Dockerfile-ComfyUI details to update: `FROM rocm-gfx803:rocm6.4.4` (line 6) -> new tag; `hipcc ... --offload-arch=gfx803 libgfx803_attn.so` compiles
  `tools/gfx803_fused_attention.hip` with clang-24 (needs a compile + `nm` check, line 98-100 does it); the base provides `python3 -m venv` only if the
  base stage keeps `python3-venv`; `start-comfyui.sh`/`container-args.sh` have no ROCm paths (grep shows none), so no change except image tags.

## 5. MIGraphX and ONNX Runtime (brief)

### Patch apply check against `src/AMDMIGraphX` (tag rocm-10.2, `92f34981c5`), `git apply --check` and `patch -p1 --dry-run`, clone untouched

| patch | result | reading |
|---|---|---|
| `patches/migraphx/dpp-int32-sum-gfx8.patch` | FAILS, hunk at `reduce.hpp:146` | the DPP macros were rewritten (`MIGRAPHX_DPP_REDUCE_ASM_FUN` at 133 and 171, `MIGRAPHX_DPP_REDUCE` at 196-205 still declares `int32_t ... prefix##sign##32` with `v_add_u32`-style names); the bug it fixes (gfx8 rejects the 3-operand `v_add_u32`) looks still present; port needed (UNVERIFIED by compile) |
| `patches/migraphx/parse-resize-fixes.patch` | FAILS (both hunks) | obsolete: fix 1 (`keep_aspect_ratio_policy="stretch"`) is in the tree (`src/onnx/parse_resize.cpp:271-274,289`); fix 2's functions `calc_neighbor_points`/`.as_standard()` no longer exist (grep empty). Same conclusion Schaka reached for 7.14 |
| `patches/migraphx/rocblas-compute-fp32-gfx803.patch` | applies, "succeeded at 51 with fuzz 1" | `get_compute_fp32_flag()` is unchanged (`rocblas.cpp:54`) |
| `patches/migraphx/*.sh` (3 drivers) | not run (they rewrite files) | need the `GFX803_*` marker greps re-checked after any port |
| `patches/onnxruntime/` (3 patches + 3 drivers) | not applicable to AMDMIGraphX; checked against ORT instead (GitHub contents API) | `mha-basic-mode-no-viable-op.patch` edits `onnxruntime/contrib_ops/rocm/bert/...`: `contrib_ops/` in `rel-1.31.1` has only `cpu cuda js webgpu` -> obsolete. The two `topk-*` patches edit `onnxruntime/core/providers/cuda/math/topk_impl.cuh` (file exists on rel-1.31.1) but 6.4.4 only compiled it hipified for the ROCm EP; with MIGraphX-only (below) it is not part of the build (UNVERIFIED that the MIGraphX EP never includes it) |

Other MIGraphX build facts at rocm-10.2: `src/targets/gpu/CMakeLists.txt:373-379` `set(MIGRAPHX_ENABLE_MLIR ON CACHE BOOL "")` then `find_package(rocMLIR ...)`: keep
`-DMIGRAPHX_ENABLE_MLIR=Off -DMIGRAPHX_USE_COMPOSABLEKERNEL=Off -DMIGRAPHX_USE_HIPBLASLT=Off`. **Our Dockerfile's `mlir.cpp` `sed` (Dockerfile:745-750; stub header 706-717) must be deleted**: the `#else` branch of
`src/targets/gpu/mlir.cpp` already defines `is_module_fusible`, `adjust_param_shapes`, `dump_mlir_to_file`, `dump_mlir_to_mxr` (lines 1588-1594) and still has the
`std::string dump_mlir(module) { return {}; }` line the sed matches (line 1545), so the sed would add duplicate definitions (compile error), and its grep guards would
pass on the already-present text. The `-I/mlir-stub` `RockEnums.h` stub is also unneeded: the include at `mlir.cpp:42` sits inside `#ifdef MIGRAPHX_MLIR`
(line 41). `-DMIGRAPHX_USE_ROCBLAS=On -DMIGRAPHX_USE_MIOPEN=On` still exist (CMakeLists.txt:98-103); new `MIGRAPHX_USE_AMDMLSS` is AUTO. Schaka needed a
`gfx_default_rocblas` HIPBLASLT-off patch at 7.14; I did not check it at rocm-10.2.

### ONNX Runtime location and EPs (all fetched 2026-11-29)

- `https://github.com/microsoft/onnxruntime`: HTTP 404; `api.github.com/repos/microsoft/onnxruntime`: 404; `git ls-remote`: "Repository not found". PyPI `onnxruntime` is
  at 1.32.0 (`requires_python >=3.11`) and its project_urls still point to `github.com/microsoft/onnxruntime/tags`. Reason for the 404 unknown (rename/removal/takedown/outage): do not depend
  on it. `github.com/onnxruntime/onnxruntime`: 404.
- `https://github.com/ROCm/onnxruntime` exists (200), default branch `main`, a fork whose API `parent`/`source` is `raymondxyang/onnxruntime`, last push 2026-11-22. It has release branches
  `rel-1.24.0 ... rel-1.28.0, rel-1.31.1` (latest I see), `rel-1.24.4-rocm7.2`, plus `gpuep/main` (VERSION_NUMBER 1.25.2), `gpuep-releases/gpuep-rel-2605..2611` and `-legacy-ep` variants (1.23.5).
  Schaka builds from `rel-1.31.1` for ROCm 10.x (docker-bake.hcl:154). Which branch/tag AMD uses for the 10.2 wheel: UNVERIFIED (TheRock does not build ORT: `grep -ri onnxruntime TheRock` empty).
- Execution providers: no `rocm` directory under `onnxruntime/core/providers/` on `rel-1.31.1`, `gpuep/main`, `gpuep-rel-2611` or their legacy branches; the `migraphx` provider is present
  on all of them (cuda and shared dirs too). `onnxruntime_USE_MIGRAPHX` option exists in `cmake/CMakeLists.txt` of `gpuep-rel-2611`. So: the ROCm EP is gone for good (same as the
  Dockerfile comment about PR #25181, lines 115-123), the MIGraphX EP still exists. The 6.4.4 argument for keeping the ROCm EP (no CK/MLIR to fuse on gfx803) cannot be kept. The docs page
  (onnxruntime.ai MIGraphX EP) lists ROCm 7.2.1 / ORT 1.23.2 as newest pairing and does not mention deprecation (the page is stale rather than informative).
- Consequence: ORT moves to the end and is optional, as decided; its three patches are all dropped; the post-build wheel rename `+gfx803` step (Dockerfile:1005-1020) stays.

## 6. Proposed stage order for the new Dockerfile

```
python-base                      FROM rocm/dev-ubuntu-26.04:10.2.0-full@sha256:818e7a79...; apt: git python3-venv ca-certificates + CMAKE_POLICY_VERSION_MINIMUM=3.5
                                 [+ uv-managed Python 3.12 if 3.14 is rejected]
 |- rocr-builder          (new)  rocm-systems projects/rocr-runtime; ROCR patches                       -> rocr-export   (libhsa-runtime64.so.1.21.0)
 |   '- clr-builder             rocm-systems projects/clr+hip; patches; -DROCM_KPACK_ENABLED=ON          -> clr-export    (libamdhip64/libhiprtc/libhiprtc-builtins, all three)
 |- llvm-builder                 llvm-project therock-10.2: amd-llvm (dylib) + comgr + device-libs patches -> llvm-export  (libLLVM.so.24.0git [+libclang-cpp, clang-24], libamd_comgr.so.3.5.0, ockl.bc)
 |- rocblas-builder              rocm-libraries cmake shared projects/rocblas; wgm + small-gemm patches      -> rocblas-export (delta: librocblas.so.5.8 + lib/rocblas/library/*gfx803*)
 |   |- rocsolver-builder        needs rocblas headers/libs (image copy is enough, ours for tests)           -> rocsolver-export
 |   '- rocsparse-builder        (uses patched clang today: needs llvm-export only if the compiler patches still change its results)  -> rocsparse-export
 |- miopen-builder               rocm-libraries projects/miopen; patches; -DMIOPEN_USE_HIPCONV=Off ...       -> miopen-export  (libMIOpen.so.1.0)
 |- rocrand/rocfft-builder (new, only if the card shows a silent drop)
 |- sgemm-shim-builder           needs rocblas headers (image)                                               -> shim .so
 |- pytorch-builder              torch + vision + audio; needs image headers + patched compiler; USE_DISTRIBUTED=0, FA off -> wheels
 |- (optional, last) migraphx-builder -> ort-builder
 '- final: FROM python-base; COPY deltas into /opt/rocm/core-10.2/{lib,lib/llvm/lib}; delete stock HIP twins; ld.so.conf.d + ldconfig; verification RUN; venv + wheels; ENV
Dockerfile-ComfyUI: FROM final tag (unchanged structure)
```

Dependencies: CLR needs ROCR (headers and link target); the HIP runtime + our ROCR + device libs are needed only at test time for libraries; rocSOLVER/rocSPARSE
link against rocBLAS (`find_package(rocblas)`); PyTorch builds with the patched compiler (Dockerfile:867 semantics) and links the image's stock rocBLAS/MIOpen/rocSOLVER
headers (stubs of the same SONAMEs), so it can run in parallel with rocblas/miopen; MIGraphX needs rocBLAS + MIOpen + (stock) hip; ORT needs MIGraphX.
Cache keys: with the "export deltas from scratch" pattern a change in one patch rebuilds only its stage and the final stage's COPY layers.

### What can be validated without the card (build, markers, static checks)

- clone and `git apply --check`/`patch --dry-run` of every patch against the pinned SHAs (done for MIGraphX above); marker greps (each driver `exit 1`s on a missing marker).
- configure/compile of every stage; `objcopy -O binary --only-section=.hip_fatbin` size check for rocBLAS/rocSOLVER/rocSPARSE (stock kpack hosts have none: our files will);
  `find -L ... -iname '*TensileLibrary*gfx803*'`; `readelf -d` SONAME/NEEDED/RPATH comparison against the stock file in the same dir; `readlink -f` of each SONAME symlink after `ldconfig`.
- compiler probes: `clang-24 -x hip --offload-arch=gfx803 --offload-device-only -S` and grep of the generated assembly (as `patches/llvm/build-llvm.sh` does for the null aperture
  base), `patches/llvm/check-comgr.sh` style hipRTC compile through the installed comgr, and a compile of the `ockl` path to prove which `ockl.bc` the driver and comgr use.
- `python -c "import torch, torchvision, torchaudio"` (imports resolve all libraries but do not need a device), `import migraphx`, `pip check`, apt resolution, the sgemm-shim symbol check
  (`nm -D`), `hipcc` build of `libgfx803_attn.so`.
- scan the final tree for device code: for each ROCm `.so` either a `.hip_fatbin` listing (`clang-offload-bundler --list`/`llvm-objdump --offloading`) or a kpack marker section; report libraries with
  neither gfx803 code nor a rebuild (the C8 class "launch silently dropped").

Only on the card: agent enumeration and dispatch with our ROCR/CLR (legacy doorbell, queue sizing, cache-invalidate packets), Tensile and fp32 GEMM correctness, MIOpen solver
correctness, device printf/assert via hostcall, the kpack behaviour of our CLR with stock kpack libraries, rocRAND/rocFFT launches, VRAM/timing, ComfyUI/LoRA end-to-end.

## 7. Time and disk expectations (estimates, not measurements, except where marked)

- Measured on 6.4.4 (docs/STACK.md:191-193): rocBLAS "several hours", MIOpen about 50 minutes, PyTorch 40-70 min with a warm ccache, imgvalidate ~15 minutes.
  Build host: 16 threads, 62 GB RAM, `$DATA` 332 GB free, `/` 99 GB free (90% used) (`nproc`, `free`, `df` above).
- Estimates for 10.2: LLVM 24 with dylib + comgr: source 1.6 GB (llvm) + 0.5 GB (clang) per sparse set; cold build ~1.5-3 h on 16 threads, link jobs 4-8 GB RAM each
  (TheRock/docs/environment_setup_guide.md:238 gives that figure) so keep `LLVM_PARALLEL_LINK_JOBS` at 2 as the current script does; ROCR+CLR 15-30 min; rocBLAS gfx803-only: same order as 6.4.4
  (hours; the Tensile tree is monorepo-hosted but the logic set for r9nano is 8 yaml files; UNVERIFIED that the generator is not slower); MIOpen ~1 h; rocSOLVER/rocSPARSE 20-60 min each;
  rocRAND/rocFFT 20-40 min each if needed; PyTorch 2.15 cold 3-5 h (ccache then 40-70 min); MIGraphX ~1 h, ORT ~1-2 h.
- Disk: base image 9.49 GB compressed; installed tree up to ~21.9 GiB (package index sum; the image's actual unpacked size UNVERIFIED, likely 18-22 GiB). Each full-tree `COPY --from=` adds a
  layer of that size; avoid. Docker build cache for LLVM + rocBLAS Tensile intermediates will need tens of GB (TheRock says "approximately 200 GB" for a full source build of all
  components and targets, README.md:48; we build a small subset). Source trees: rocm-libraries sparse subset ~1.5 GB, llvm ~2.2 GB, rocm-systems subset ~50 MB.
- Plan for >= 150 GB free on the Docker data root during the first full build; check the docker root's filesystem before starting (not checked: no docker commands allowed).

## 8. Top risks and open questions

1. Compiler swap model: libLLVM.so/clang-24 dylib layout and libc++ choice must match the stock `clang-24`, `lld`, and comgr; the old "copy one clang binary" is gone. Needs a probe-heavy stage.
2. kpack: CLR built without `ROCM_KPACK_ENABLED` may break loading of the stock libraries that stay (hipBLASLt, RCCL...) even for gfx803 (UNVERIFIED); every kpack-only library without gfx803
   code is a silent-drop candidate (rocRAND, rocFFT; rocBLAS/rocSOLVER/rocSPARSE are rebuilt).
3. The ldconfig/duplicate-SONAME hazard for the HIP libs (1.2) and symlink traps in COPY (1.3): both silent, both need post-copy verification stages.
4. Whole-tree COPY pattern multiplies a ~20 GiB tree per stage: convert to delta exports.
5. Source drift: DPP reduce patch no longer applies; resize patch obsolete; ORT patches obsolete; MIGraphX mlir.cpp sed would break the build; LLVM/ROCR/CLR patches need re-diffing (other surveys).
6. Python version choice (3.12 via uv vs system 3.14) and GCC 15/CMake 4 fallout in third-party code.
7. ORT: upstream repo 404; fork branch choice (`rel-1.31.1` vs `gpuep-*`) unconfirmed for ROCm 10.2.
Open questions for the user: Python 3.12 or 3.14; PyTorch from `ROCm/pytorch release/2.15` or upstream `v2.15.0`; build rocRAND/rocFFT now or wait for evidence; keep stock `hipBLASLt`/`CK` payload in the image (about 3 GiB unused) or strip it in a final layer (a strip step cannot shrink earlier layers).

## Appendix: evidence files and URLs

- Image config and manifest: `https://registry-1.docker.io/v2/rocm/dev-ubuntu-26.04/manifests/10.2.0-full` and blob `sha256:8508f9be81ceace948e2ae91927d7aa517f7eefab27658208ef5ed2273c04686`.
- apt index: `https://stable.repo.amd.com/rocm/core/packages/ubuntu2604/dists/stable/main/binary-amd64/Packages.gz` (1424 entries; `10.0.0-4`, `10.1.0-3`, `10.2.0-2`); unpacked debs (data lists, control scripts) live in the session scratchpad `debs/x/`, not in the repo.
- TheRock: `dockerfiles/install_rocm_packages.sh`, `dockerfiles/rocm_runtime.Dockerfile`, `docs/rfcs/RFC0008*`, `RFC0009*`, `docs/packaging/*`, `core/CMakeLists.txt`, `compiler/CMakeLists.txt`, `compiler/pre_hook_amd-llvm.cmake`, `cmake/therock_amdgpu_targets.cmake`, `external-builds/pytorch/README.md`.
- Schaka prior art (unverified, used for pointers only): `schaka/rocm7.14/MIGRATION_NOTES.md` (ldconfig finding, ORT, 7.14 build fixes), `schaka/docker/final.Dockerfile`, `schaka/scripts/build/{rocblas,rocr-clr,final-rocm,miopen}.sh`, `schaka/scripts/clone-sparse.sh`, `schaka/docker/python-base.Dockerfile`.
