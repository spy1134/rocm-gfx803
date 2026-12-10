# syntax=docker/dockerfile:1
# Polaris / gfx803 base image on ROCm 10.2.
#
# ROCm 10.2's ROCR-Runtime cannot run a gfx803 card as shipped: it drops every
# GPU whose KFD doorbell type is 0 or 1, which is what Polaris reports; it no
# longer maps a GFX7/8 AQL ring the way KFD requires, so no queue larger than
# 64 packets can be created; it advertises images on gfx803 that its image
# code cannot serve, so HIP rejects the card; and it creates no SDMA copy
# engine for GFX7/8, so every host copy runs as a blit kernel that competes
# with compute instead of overlapping it. Its libhsakmt also maps pinned host
# memory as shared anonymous memory, which the host keeps in 4 KiB pages that
# compaction moves, and every move stalls the GPU for as long as the whole
# buffer takes to fault in again (about a second for tens of GB).
# libhsa-runtime64 is rebuilt here with patches/rocr/. CLR (libamdhip64, libhiprtc, libhiprtc-builtins) is
# rebuilt with patches/clr/, because the gfx8 command processor does not keep
# the shader caches coherent between dispatches. ockl.bc is rebuilt with
# patches/device-libs/, because device printf and assert() hang on gfx8
# without it. The AMDGPU code generator (libLLVM.so, its static archive, and
# libamd_comgr with its embedded device libraries) is rebuilt with
# patches/llvm/, because LLVM generates wrong gfx8 code for non-inlined
# functions that need implicit kernel arguments, for generic accesses that
# land in LDS, for dynamic LDS reached through wider types, for saturating
# adds with a literal, and for called functions that return with their own
# M0, because its SLP vectorizer groups i8 arithmetic that gfx8 has to split
# again, at twice the registers, and prices 16-bit casts in a way that makes
# it build vectors gfx8 has to unpack; because its instruction selector
# splits a 24-bit multiply-add whose byte operand is shared by other
# multiplies into an SDWA multiply and a separate add, which makes llama.cpp's
# q4_K matrix kernels spill; and because its scheduler keeps a
# re-scheduled region that no longer fits the register file (the upstream
# fix, backported) or, where both orders exceed it, the order with the lower
# peak rather than the one that spills less. rocBLAS (with its Tensile kernels),
# rocSOLVER and rocSPARSE carry no gfx803 code in the base image and are built here for
# gfx803 with that compiler, rocBLAS after patches/rocblas/ has corrected the
# Tensile kernel writer that generates wrong gfx803 assembly, rocSOLVER with its wave
# size corrected for GFX8. MIOpen is rebuilt with patches/miopen/: a Winograd
# solver for 3x3 convolutions on gfx8, and fixes for grouped fused direct
# convolutions, the product reduction and the batch-norm training kernels.
# The SGEMM shim (patches/sgemm-shim-batched/), which
# takes rocBLAS's fp32 and fp16 GEMMs onto faster kernels, is preloaded.
# PyTorch, torchvision and torchaudio are built from AMD's forks for gfx803
# with that compiler and patches/pytorch/ (64-lane warps in gfx8 device code,
# int8 matrix products on rocBLAS), into a Python 3.12 environment in /opt/venv.
# The reasons are in the patch headers. Every other library is the base
# image's own. gfx803 has no HIP image or texture objects with this runtime.
# The last step checks the finished image (runtime/check-image.sh); images
# built on this one run the same check as their last step.
#
# Build, from the repository root:
#   docker build -t rocm-gfx803:rocm10.2 -f Dockerfile .
#   docker build -t rocm-gfx803:rocm10.2-toolchain --target toolchain -f Dockerfile .
# or ./setup.sh, which builds these and the ComfyUI and Ollama images in order.
# Pinned by digest as well as tag: AMD can re-push a tag, and a moved base
# changes every stage below.
ARG BASE_IMAGE=rocm/dev-ubuntu-26.04:10.2.0-full@sha256:818e7a795c091e5b5334bd309566b0b70d6ef274d8133d081a75a7fbc1100fab
# The CLR build takes this many parallel jobs, and the LLVM build
# LLVM_PARALLEL_LEVEL (at most 14). The defaults keep the machine usable while
# it builds; at 4 the LLVM stage takes hours, so pass larger values with
# --build-arg when the machine is otherwise idle.
ARG BUILD_PARALLEL_LEVEL=4
ARG LLVM_PARALLEL_LEVEL=4
# TheRock's build image at the TheRock commit of the base image
# (.github/workflows/*.yml there pin this digest).
ARG LLVM_BUILD_IMAGE=ghcr.io/rocm/therock_build_manylinux_x86_64@sha256:cf4f6d9909056906e4a1c0bc4c245658a0af4c6a6174082a86adfa2d518b7aeb

FROM ${BASE_IMAGE} AS rocr-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake ninja-build pkgconf xxd \
    && rm -rf /var/lib/apt/lists/*
# The commit that tag therock-10.2 points to, which the base image's
# share/therock/therock_manifest.json names for rocm-systems. Only ROCR is
# checked out of the monorepo.
ARG ROCM_SYSTEMS_COMMIT=43fa692e568e65a1fb84f2d1c74415b042839f10
RUN git init -q /rocm-systems \
    && cd /rocm-systems \
    && git remote add origin https://github.com/ROCm/rocm-systems.git \
    && git sparse-checkout set projects/rocr-runtime \
    && git fetch -q --depth 1 --filter=blob:none origin "$ROCM_SYSTEMS_COMMIT" \
    && git checkout -q FETCH_HEAD
COPY patches/rocr /patches/rocr
RUN sh /patches/rocr/build-rocr.sh prepare
RUN sh /patches/rocr/build-rocr.sh build

FROM scratch AS rocr-export
COPY --from=rocr-builder /rocr-out/ /

FROM ${BASE_IMAGE} AS clr-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake ninja-build pkgconf libgl-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*
# CLR generates hip_prof_str.h (the profiler's API table) from the HIP headers
# with CppHeaderParser; Ubuntu does not package it.
RUN pip3 install --no-cache-dir --break-system-packages CppHeaderParser==2.7.4
# Same rocm-systems commit as ROCR; CLR builds from projects/clr, takes the HIP
# headers and VERSION file from projects/hip, and the HIP capture layer's
# archive format headers from projects/hrr.
ARG ROCM_SYSTEMS_COMMIT=43fa692e568e65a1fb84f2d1c74415b042839f10
RUN git init -q /rocm-systems \
    && cd /rocm-systems \
    && git remote add origin https://github.com/ROCm/rocm-systems.git \
    && git sparse-checkout set projects/clr projects/hip projects/hrr \
    && git fetch -q --depth 1 --filter=blob:none origin "$ROCM_SYSTEMS_COMMIT" \
    && git checkout -q FETCH_HEAD
COPY patches/clr /patches/clr
RUN sh /patches/clr/build-clr.sh prepare
ARG BUILD_PARALLEL_LEVEL
RUN BUILD_PARALLEL_LEVEL=${BUILD_PARALLEL_LEVEL} sh /patches/clr/build-clr.sh build

FROM scratch AS clr-export
COPY --from=clr-builder /clr-out/ /

FROM ${BASE_IMAGE} AS devlibs-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
# The llvm-project commit of tag therock-10.2, which the image's clang reports
# and the base image's therock_manifest.json names.
ARG LLVM_COMMIT=bdc35841c97ff51400273b91d7bc05c96e19c2d9
RUN git init -q /llvm-project \
    && cd /llvm-project \
    && git remote add origin https://github.com/ROCm/llvm-project.git \
    && git sparse-checkout set amd/device-libs \
    && git fetch -q --depth 1 --filter=blob:none origin "$LLVM_COMMIT" \
    && git checkout -q FETCH_HEAD
COPY patches/device-libs /patches/device-libs
RUN sh /patches/device-libs/build-device-libs.sh prepare
RUN sh /patches/device-libs/build-device-libs.sh build

FROM scratch AS devlibs-export
COPY --from=devlibs-builder /devlibs-out/ /

FROM ${BASE_IMAGE} AS rocm-base

# AMD builds libLLVM.so in TheRock's manylinux build image with gcc-toolset-13,
# and the stock LLVM tools import C++ library functions from it that only that
# toolchain puts there (patches/llvm/build-llvm-10.2.sh), so the replacement is
# built in the same image: the digest TheRock's workflows pin at the commit the
# base image's therock_manifest.json names. zlib and zstd are the base image's
# own (rocm_sysdeps), as the stock library links them.
FROM ${LLVM_BUILD_IMAGE} AS llvm-builder
COPY --from=rocm-base /opt/rocm/core-10.2/lib/rocm_sysdeps /opt/rocm/core-10.2/lib/rocm_sysdeps
# Same llvm-project commit as the device libraries. LLVM's configure step
# needs libc's shared headers and lld needs libunwind's; the rest of the
# monorepo stays out of the checkout.
ARG LLVM_COMMIT=bdc35841c97ff51400273b91d7bc05c96e19c2d9
RUN git init -q /llvm-project \
    && cd /llvm-project \
    && git remote add origin https://github.com/ROCm/llvm-project.git \
    && git sparse-checkout set llvm clang lld cmake third-party libc libunwind amd/device-libs amd/comgr \
    && git fetch -q --depth 1 --filter=blob:none origin "$LLVM_COMMIT" \
    && git checkout -q FETCH_HEAD
# The SPIR-V translator that the stock libamd_comgr links: the commit of
# TheRock's compiler/spirv-llvm-translator submodule at the base image's
# TheRock commit, and the SPIRV-Headers commit its spirv-headers-tag.conf names.
ARG SPIRV_TRANSLATOR_COMMIT=24a9abfe0af17e3d2a0b37abfc3d21bf56a3ac2d
ARG SPIRV_HEADERS_COMMIT=575b6512579ebde466ed3dfc04e413439d14d95d
RUN git init -q /spirv-llvm-translator \
    && cd /spirv-llvm-translator \
    && git remote add origin https://github.com/ROCm/SPIRV-LLVM-Translator.git \
    && git fetch -q --depth 1 origin "$SPIRV_TRANSLATOR_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && git init -q /spirv-headers \
    && cd /spirv-headers \
    && git remote add origin https://github.com/KhronosGroup/SPIRV-Headers.git \
    && git fetch -q --depth 1 origin "$SPIRV_HEADERS_COMMIT" \
    && git checkout -q FETCH_HEAD
COPY patches/llvm /patches/llvm
COPY patches/device-libs /devlibs-patches
RUN sh /patches/llvm/build-llvm-10.2.sh prepare
ARG LLVM_PARALLEL_LEVEL
RUN BUILD_PARALLEL_LEVEL=${LLVM_PARALLEL_LEVEL} sh /patches/llvm/build-llvm-10.2.sh build
RUN BUILD_PARALLEL_LEVEL=${LLVM_PARALLEL_LEVEL} sh /patches/llvm/build-llvm-10.2.sh comgr
RUN sh /patches/llvm/build-llvm-10.2.sh install

# The rebuilt files are compared with the stock ones in the base image before
# anything takes them.
FROM ${BASE_IMAGE} AS llvm-check
COPY --from=llvm-builder /llvm-out/ /llvm-out/
COPY patches/llvm /patches/llvm
RUN sh /patches/llvm/build-llvm-10.2.sh check

FROM scratch AS llvm-export
COPY --from=llvm-check /llvm-out/ /

# The runtime and the compiler; the math libraries below build in stages
# that start here, so that their device code goes through the patched code
# generator, and the image itself is this stage plus their libraries.
FROM ${BASE_IMAGE} AS toolchain
# /opt/rocm/lib is a chain of symlinks (alternatives) to core-10.2/lib, and a
# wildcard copy through a symlinked directory can silently match nothing, so
# files go to the real directory by name, and the check below fails the build
# unless every expected library arrived.
COPY --from=rocr-export / /tmp/rebuilt/
COPY --from=clr-export / /tmp/rebuilt/
# A stock file that shares the SONAME of a rebuilt one lets ldconfig pick
# either, so every regular file with that SONAME goes before the rebuilt one
# comes in. Afterwards the SONAME link must resolve to the rebuilt file, no
# other file of the family may exist anywhere in the image, and ldconfig must
# not have moved any other link in the directory. libhiprtc carries ROCclr's
# flags too, so the CLR markers prove both CLR files come from this build.
RUN set -eu; \
    lib=/opt/rocm/core-10.2/lib; \
    expected="libamdhip64.so.7 libhiprtc-builtins.so.7 libhiprtc.so.7 libhsa-runtime64.so.1"; \
    soname() { readelf -d "$1" | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }; \
    [ "$(readlink -f /opt/rocm/lib)" = "$lib" ] || { echo "FATAL: /opt/rocm/lib does not resolve to $lib" >&2; exit 1; }; \
    staged=$(for new in /tmp/rebuilt/*; do soname "$new"; done | sort | tr '\n' ' '); \
    [ "$staged" = "$expected " ] || { echo "FATAL: staged SONAMEs '$staged', expected '$expected'" >&2; exit 1; }; \
    for new in /tmp/rebuilt/*; do \
        so=$(soname "$new"); \
        for f in "$lib/${so%%.so*}".so*; do \
            if [ -f "$f" ] && [ ! -L "$f" ] && [ "$(soname "$f")" = "$so" ]; then rm -f "$f"; fi; \
        done; \
        cp "$new" "$lib/"; \
    done; \
    find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-before; \
    echo "$lib" > /etc/ld.so.conf.d/rocm.conf; \
    ldconfig; \
    find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-after; \
    if ! diff /tmp/links-before /tmp/links-after; then echo "FATAL: ldconfig moved links in $lib" >&2; exit 1; fi; \
    for new in /tmp/rebuilt/*; do \
        so=$(soname "$new"); \
        resolved=$(readlink -f "$lib/$so"); \
        if ! cmp "$new" "$resolved"; then echo "FATAL: $lib/$so resolves to $resolved, not the rebuilt file" >&2; exit 1; fi; \
        twins=$(find / -xdev -type f -name "${so%%.so*}.so*" ! -path "$resolved" ! -path '/tmp/rebuilt/*' 2>/dev/null); \
        if [ -n "$twins" ]; then echo "FATAL: other files of the $so family: $twins" >&2; exit 1; fi; \
        if ! ldconfig -p | grep -q -F "$so (libc6,x86-64) => $lib/$so"; then echo "FATAL: no ldconfig entry $so in $lib" >&2; exit 1; fi; \
    done; \
    resolved=$(readlink -f "$lib/libhsa-runtime64.so.1"); \
    grep -a -q -F '(only types 0, 1 and 2 are supported)' "$resolved" \
        || { echo "FATAL: $resolved lacks the legacy doorbell patch" >&2; exit 1; }; \
    grep -a -q -F 'GFX7/8 AQL ring buffers must be double-mapped system memory' "$resolved" \
        || { echo "FATAL: $resolved lacks the double-mapped ring patch" >&2; exit 1; }; \
    grep -a -q -F 'Image support unavailable for GPU agent' "$resolved" \
        || { echo "FATAL: $resolved lacks the image support patch" >&2; exit 1; }; \
    for so in libamdhip64.so.7 libhiprtc.so.7; do \
        resolved=$(readlink -f "$lib/$so"); \
        for marker in CLR_GFX8_TC_INVALIDATE CLR_GFX8_TC_RECORD_FENCE; do \
            grep -a -q -F "$marker" "$resolved" || { echo "FATAL: $resolved lacks $marker" >&2; exit 1; }; \
        done; \
    done; \
    rm -rf /tmp/rebuilt /tmp/links-before /tmp/links-after
# clang links ockl.bc from the device-library directory; /opt/rocm/amdgcn is a
# symlink chain to it. comgr links its own embedded copy, which the LLVM stage
# builds from the same patched source.
COPY --from=devlibs-export /ockl.bc /opt/rocm/core-10.2/lib/llvm/amdgcn/bitcode/ockl.bc
RUN set -eu; \
    bc=/opt/rocm/core-10.2/lib/llvm/amdgcn/bitcode/ockl.bc; \
    [ "$(readlink -f /opt/rocm/amdgcn/bitcode/ockl.bc)" = "$bc" ] \
        || { echo "FATAL: /opt/rocm/amdgcn/bitcode/ockl.bc does not resolve to $bc" >&2; exit 1; }; \
    n=$(find / -xdev -type f -name ockl.bc 2>/dev/null | wc -l); \
    [ "$n" -eq 1 ] || { echo "FATAL: $n ockl.bc files in the image" >&2; exit 1; }; \
    /opt/rocm/core-10.2/lib/llvm/bin/llvm-dis -o - "$bc" | grep -q 'call void asm sideeffect "", "v"' \
        || { echo "FATAL: $bc lacks the signal-atomic patch" >&2; exit 1; }
# The AMDGPU code generator is in three files of the base image: libLLVM.so,
# which clang, lld, opt and every other LLVM tool load; the static archive for
# anything that links LLVM itself; and libamd_comgr, which links LLVM
# statically and embeds its own device libraries. All three are replaced, and
# a build-time search fails the image if any other file still carries the
# code generator. The probes compile with the image's own clang and comgr and
# must show the patched code.
COPY --from=llvm-export / /tmp/rebuilt-llvm/
COPY patches/llvm/check-codegen-10.2.sh patches/llvm/check-codegen-10.2-remat.ll patches/llvm/check-codegen-10.2-fattn.ll patches/llvm/check-comgr-10.2.sh /tmp/llvm-checks/
RUN set -eu; \
    lib=/opt/rocm/core-10.2/lib; \
    for f in llvm/lib/libLLVM.so.24.0git llvm/lib/libLLVMAMDGPUCodeGen.a libamd_comgr.so.3.5.0; do \
        new=/tmp/rebuilt-llvm/${f##*/}; \
        [ -f "$new" ] || { echo "FATAL: the LLVM stage did not export ${f##*/}" >&2; exit 1; }; \
        [ -f "$lib/$f" ] && [ ! -L "$lib/$f" ] || { echo "FATAL: the base image has no regular file $lib/$f to replace" >&2; exit 1; }; \
        cp "$new" "$lib/$f"; \
    done; \
    find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-before; \
    ldconfig; \
    find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-after; \
    if ! diff /tmp/links-before /tmp/links-after; then echo "FATAL: ldconfig moved links in $lib" >&2; exit 1; fi; \
    for pair in "llvm/lib/libLLVM.so libLLVM.so.24.0git" "llvm/lib/libLLVM-24git.so libLLVM.so.24.0git" \
                "llvm/lib/libLLVMAMDGPUCodeGen.a libLLVMAMDGPUCodeGen.a" \
                "libamd_comgr.so libamd_comgr.so.3.5.0" "libamd_comgr.so.3 libamd_comgr.so.3.5.0"; do \
        set -- $pair; \
        resolved=$(readlink -f "$lib/$1"); \
        cmp "$resolved" "/tmp/rebuilt-llvm/$2" || { echo "FATAL: $lib/$1 resolves to $resolved, not the rebuilt $2" >&2; exit 1; }; \
    done; \
    for family in 'libLLVM.so*' 'libamd_comgr.so*' 'libLLVMAMDGPUCodeGen.a'; do \
        n=$(find / -xdev -type f -name "$family" ! -path '/tmp/rebuilt-llvm/*' 2>/dev/null | wc -l); \
        [ "$n" -eq 1 ] || { echo "FATAL: $n regular files named $family in the image" >&2; exit 1; }; \
    done; \
    ldconfig -p | grep -q -F "libamd_comgr.so.3 (libc6,x86-64) => $lib/libamd_comgr.so.3" \
        || { echo "FATAL: no ldconfig entry libamd_comgr.so.3 in $lib" >&2; exit 1; }; \
    carriers=$(grep -r -l -F --binary-files=binary 'si-fold-operands' /opt /usr 2>/dev/null | sort | tr '\n' ' '); \
    [ "$carriers" = "$lib/libamd_comgr.so.3.5.0 $lib/llvm/lib/libLLVM.so.24.0git $lib/llvm/lib/libLLVMAMDGPUCodeGen.a " ] \
        || { echo "FATAL: files carrying the AMDGPU code generator: $carriers" >&2; exit 1; }; \
    sh /tmp/llvm-checks/check-codegen-10.2.sh "$lib/llvm/bin/clang" fixed; \
    sh /tmp/llvm-checks/check-comgr-10.2.sh "$lib" fixed; \
    rm -rf /tmp/rebuilt-llvm /tmp/llvm-checks /tmp/links-before /tmp/links-after

# rocBLAS, rocSOLVER and rocSPARSE live in rocm-libraries; their own
# repositories have no ROCm 10 tags. The commit is the one tag therock-10.2
# points to and the base image's therock_manifest.json names. rocBLAS finds
# Tensile in shared/tensile.
FROM toolchain AS math-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake ninja-build pkgconf python3-venv python3-pip \
        libmsgpack-cxx-dev libfmt-dev \
    && rm -rf /var/lib/apt/lists/*
ARG ROCM_LIBRARIES_COMMIT=8faffed0f978198ccf6fcfbd57e8db6afc83f35f
RUN git init -q /rocm-libraries \
    && cd /rocm-libraries \
    && git remote add origin https://github.com/ROCm/rocm-libraries.git \
    && git sparse-checkout set projects/rocblas projects/rocsolver projects/rocsparse shared/tensile \
    && git fetch -q --depth 1 --filter=blob:none origin "$ROCM_LIBRARIES_COMMIT" \
    && git checkout -q FETCH_HEAD
COPY patches/llvm/check-codegen-10.2.sh patches/llvm/check-codegen-10.2-remat.ll patches/llvm/check-codegen-10.2-fattn.ll /patches/llvm/

# Tensile's virtual environment installs its Python packages from PyPI at
# configure time.
FROM math-builder AS rocblas-builder
COPY patches/rocblas/build-rocblas-10.2.sh patches/rocblas/tensile-gfx803-wgm-vgpr-clobber-10.2.sh \
     patches/rocblas/tensile-gfx803-wgm-vgpr-clobber-10.2.patch /patches/rocblas/
RUN sh /patches/rocblas/build-rocblas-10.2.sh prepare
ARG BUILD_PARALLEL_LEVEL
RUN BUILD_PARALLEL_LEVEL=${BUILD_PARALLEL_LEVEL} sh /patches/rocblas/build-rocblas-10.2.sh build
RUN sh /patches/rocblas/build-rocblas-10.2.sh stage

FROM scratch AS rocblas-export
COPY --from=rocblas-builder /rocblas-out/ /

FROM math-builder AS rocsolver-builder
COPY patches/rocsolver/build-rocsolver-10.2.sh patches/rocsolver/rocsolver-gfx8-wavesize-10.2.sh \
     patches/rocsolver/rocsolver-gfx8-wavesize-10.2.patch /patches/rocsolver/
RUN sh /patches/rocsolver/build-rocsolver-10.2.sh prepare
ARG BUILD_PARALLEL_LEVEL
RUN BUILD_PARALLEL_LEVEL=${BUILD_PARALLEL_LEVEL} sh /patches/rocsolver/build-rocsolver-10.2.sh build
RUN sh /patches/rocsolver/build-rocsolver-10.2.sh stage

FROM scratch AS rocsolver-export
COPY --from=rocsolver-builder /rocsolver-out/ /

FROM math-builder AS rocsparse-builder
COPY patches/rocsparse/build-rocsparse-10.2.sh patches/rocsparse/check-clang.sh /patches/rocsparse/
RUN sh /patches/rocsparse/build-rocsparse-10.2.sh prepare
ARG BUILD_PARALLEL_LEVEL
RUN BUILD_PARALLEL_LEVEL=${BUILD_PARALLEL_LEVEL} sh /patches/rocsparse/build-rocsparse-10.2.sh build
RUN sh /patches/rocsparse/build-rocsparse-10.2.sh stage

FROM scratch AS rocsparse-export
COPY --from=rocsparse-builder /rocsparse-out/ /

# The SGEMM shim the image preloads (its header says why), and the first,
# narrower shim, kept for A/B comparisons only. Their own stage, so that a
# shim change rebuilds nothing else.
FROM toolchain AS shim-builder
COPY patches/sgemm-shim-batched/ /shim-src/batched/
COPY patches/rocblas/sgemm-shim/ /shim-src/original/
RUN mkdir -p /shim-out \
    && hipcc -O2 -fPIC -shared --offload-arch=gfx803 /shim-src/batched/sgemm_shim.cpp \
        -o /shim-out/libgfx803_sgemm_shim_batched.so -lrocblas -ldl \
    && hipcc -O2 -fPIC -shared --offload-arch=gfx803 /shim-src/original/sgemm_shim.cpp \
        -o /shim-out/libgfx803_sgemm_shim.so -lrocblas -ldl \
    && for sym in rocblas_sgemm rocblas_gemm_ex rocblas_sgemm_strided_batched rocblas_gemm_strided_batched_ex; do \
        nm -D --defined-only /shim-out/libgfx803_sgemm_shim_batched.so | grep -qw "$sym" \
            || { echo "FATAL: the shim does not export $sym" >&2; exit 1; }; \
    done

# MIOpen and MIOpenDriver, from their own sparse checkout so that a MIOpen
# patch rebuilds nothing else. The build links against the base image's
# rocBLAS headers and SONAME; at run time the library loads the gfx803 rocBLAS
# of the final stage. The stage starts from toolchain, not from the final
# image, so that no build step runs with the preloaded SGEMM shim.
FROM toolchain AS miopen-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake ninja-build pkgconf bzip2 \
        libsqlite3-dev libbz2-dev libzstd-dev \
    && rm -rf /var/lib/apt/lists/*
ARG ROCM_LIBRARIES_COMMIT=8faffed0f978198ccf6fcfbd57e8db6afc83f35f
RUN git init -q /rocm-libraries \
    && cd /rocm-libraries \
    && git remote add origin https://github.com/ROCm/rocm-libraries.git \
    && git sparse-checkout set projects/miopen \
    && git fetch -q --depth 1 --filter=blob:none origin "$ROCM_LIBRARIES_COMMIT" \
    && git checkout -q FETCH_HEAD
COPY patches/llvm/check-codegen-10.2.sh patches/llvm/check-codegen-10.2-remat.ll patches/llvm/check-codegen-10.2-fattn.ll /patches/llvm/
COPY patches/miopen/build-miopen-10.2.sh \
     patches/miopen/reduce-prod-wrong-identity-10.2.sh patches/miopen/reduce-prod-wrong-identity-10.2.patch \
     patches/miopen/conv-direct-fwd-grouped-oob-10.2.sh patches/miopen/conv-direct-fwd-grouped-oob-10.2.patch \
     patches/miopen/bn-spatial-variant1-unaligned-hw-10.2.sh patches/miopen/bn-spatial-variant1-unaligned-hw-10.2.patch \
     patches/miopen/miopendriver-bn-reference-epsilon-10.2.sh patches/miopen/miopendriver-bn-reference-epsilon-10.2.patch \
     patches/miopen/winograd-f2x3-hip-gfx803-10.2.sh patches/miopen/winograd-f2x3-hip-gfx803-10.2.patch \
     /patches/miopen/
RUN sh /patches/miopen/build-miopen-10.2.sh prepare
RUN sh /patches/miopen/build-miopen-10.2.sh configure
ARG BUILD_PARALLEL_LEVEL
RUN BUILD_PARALLEL_LEVEL=${BUILD_PARALLEL_LEVEL} sh /patches/miopen/build-miopen-10.2.sh build
RUN sh /patches/miopen/build-miopen-10.2.sh stage

FROM scratch AS miopen-export
COPY --from=miopen-builder /miopen-out/ /

# PyTorch, torchvision and torchaudio as wheels, from AMD's forks at the
# release branches' commits, with Python 3.12 from uv (Ubuntu 26.04 ships only
# 3.14, and the rest of the stack stays on 3.12 for now). The stage starts
# from toolchain, so the patched compiler builds the device code and no step
# runs with the preloaded shim; it links against the base image's math
# libraries, whose SONAMEs the gfx803 builds keep.
FROM toolchain AS pytorch-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git build-essential pkg-config ccache python3-venv \
        libopenblas-dev libomp-dev libdrm-dev \
    && rm -rf /var/lib/apt/lists/*
ARG UV_VERSION=0.13.10
ARG PYTHON_VERSION=3.12.16
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_NO_CACHE=1
RUN python3 -m venv /opt/uv \
    && /opt/uv/bin/pip install --no-cache-dir "uv==${UV_VERSION}" \
    && /opt/uv/bin/uv python install "${PYTHON_VERSION}" \
    && /opt/uv/bin/uv venv --seed -p "${PYTHON_VERSION}" --python-preference only-managed /build-venv
ENV PATH=/build-venv/bin:$PATH
ARG PYTORCH_COMMIT=59c089ffa3829716bd6c1347b09c5e9dd217e1d3
ARG VISION_COMMIT=e42907033b8db78fb39fb1e6db072b7f1e0aafe8
ARG AUDIO_COMMIT=5a0073f9485506b41f7fa9479d2019cb2a86ebca
RUN set -e; for r in "pytorch $PYTORCH_COMMIT" "vision $VISION_COMMIT" "audio $AUDIO_COMMIT"; do \
        set -- $r; \
        git init -q "/$1"; \
        git -C "/$1" fetch -q --depth 1 "https://github.com/ROCm/$1.git" "$2"; \
        git -C "/$1" checkout -q FETCH_HEAD; \
        git -C "/$1" submodule update -q --init --recursive --depth 1 --jobs 8; \
    done
RUN /opt/uv/bin/uv pip install -p /build-venv/bin/python -r /pytorch/requirements-build.txt build==1.6.1 wheel==0.48.0
COPY patches/llvm/check-codegen-10.2.sh patches/llvm/check-codegen-10.2-remat.ll patches/llvm/check-codegen-10.2-fattn.ll /patches/llvm/
COPY patches/pytorch/build-pytorch-2.15.sh \
     patches/pytorch/gfx803-c10-warp-size-64-2.15.sh patches/pytorch/gfx803-c10-warp-size-64-2.15.patch \
     patches/pytorch/gfx803-int8-gemm-rocblas-2.15.sh patches/pytorch/gfx803-int8-gemm-rocblas-2.15.patch \
     /patches/pytorch/
RUN sh /patches/pytorch/build-pytorch-2.15.sh prepare
ARG BUILD_PARALLEL_LEVEL
RUN --mount=type=cache,target=/root/.cache/ccache,id=gfx803-pytorch-2.15-ccache \
    BUILD_PARALLEL_LEVEL=${BUILD_PARALLEL_LEVEL} sh /patches/pytorch/build-pytorch-2.15.sh torch
RUN BUILD_PARALLEL_LEVEL=${BUILD_PARALLEL_LEVEL} sh /patches/pytorch/build-pytorch-2.15.sh vision
RUN BUILD_PARALLEL_LEVEL=${BUILD_PARALLEL_LEVEL} sh /patches/pytorch/build-pytorch-2.15.sh audio

FROM scratch AS pytorch-export
COPY --from=pytorch-builder /wheels/ /

FROM toolchain
# The three libraries replace the stock files by name, as the runtime ones
# above do; rocBLAS's Tensile files for gfx803 go into their own directory
# under rocblas/library, which rocBLAS searches before the flat layout of the
# stock files. Afterwards each SONAME link must resolve to the rebuilt file and
# no other file of the family may exist in the image.
COPY --from=rocblas-export / /tmp/rebuilt-math/
COPY --from=rocsolver-export / /tmp/rebuilt-math/
COPY --from=rocsparse-export / /tmp/rebuilt-math/
RUN set -eu; \
    lib=/opt/rocm/core-10.2/lib; \
    soname() { readelf -d "$1" | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }; \
    [ ! -e "$lib/rocblas/library/gfx803" ] || { echo "FATAL: the base image already has $lib/rocblas/library/gfx803" >&2; exit 1; }; \
    cp -r /tmp/rebuilt-math/lib/rocblas/library/gfx803 "$lib/rocblas/library/"; \
    find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-before; \
    for so in librocblas.so.5 librocsolver.so.0 librocsparse.so.1; do \
        stock=$(readlink -f "$lib/$so"); \
        new=/tmp/rebuilt-math/lib/${stock##*/}; \
        [ -f "$new" ] || { echo "FATAL: no rebuilt ${stock##*/} for $so" >&2; exit 1; }; \
        [ "$(soname "$new")" = "$so" ] || { echo "FATAL: ${new##*/} has SONAME $(soname "$new"), expected $so" >&2; exit 1; }; \
        cp "$new" "$stock"; \
    done; \
    ldconfig; \
    find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-after; \
    if ! diff /tmp/links-before /tmp/links-after; then echo "FATAL: ldconfig moved links in $lib" >&2; exit 1; fi; \
    for so in librocblas.so.5 librocsolver.so.0 librocsparse.so.1; do \
        resolved=$(readlink -f "$lib/$so"); \
        cmp "$resolved" "/tmp/rebuilt-math/lib/${resolved##*/}" || { echo "FATAL: $lib/$so resolves to $resolved, not the rebuilt file" >&2; exit 1; }; \
        twins=$(find / -xdev -type f -name "${so%%.so*}.so*" ! -path "$resolved" ! -path '/tmp/rebuilt-math/*' 2>/dev/null); \
        [ -z "$twins" ] || { echo "FATAL: other files of the $so family: $twins" >&2; exit 1; }; \
        ldconfig -p | grep -q -F "$so (libc6,x86-64) => $lib/$so" || { echo "FATAL: no ldconfig entry $so in $lib" >&2; exit 1; }; \
        objcopy -O binary --only-section=.hip_fatbin "$resolved" /tmp/fatbin.bin; \
        grep -a -q 'amdgcn-amd-amdhsa--gfx803' /tmp/fatbin.bin || { echo "FATAL: $resolved has no gfx803 code object" >&2; exit 1; }; \
    done; \
    [ -f "$lib/rocblas/library/gfx803/TensileLibrary_lazy_gfx803.dat" ] \
        || { echo "FATAL: no gfx803 Tensile library in $lib/rocblas/library/gfx803" >&2; exit 1; }; \
    rm -rf /tmp/rebuilt-math /tmp/links-before /tmp/links-after /tmp/fatbin.bin
# MIOpen replaces the stock library by name, with the same checks; the stock
# MIOpenDriver goes as well, since its build matches the stock library. The
# per-architecture Composable Kernel plugins (libMIOpenCKGroupedConv_gfx*)
# stay: MIOpen loads one only for the GPU it runs on, and there is none for
# gfx803.
COPY --from=miopen-export / /tmp/rebuilt-miopen/
RUN set -eu; \
    lib=/opt/rocm/core-10.2/lib; so=libMIOpen.so.1; \
    soname() { readelf -d "$1" | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }; \
    stock=$(readlink -f "$lib/$so"); \
    new=/tmp/rebuilt-miopen/lib/${stock##*/}; \
    [ -f "$new" ] || { echo "FATAL: no rebuilt ${stock##*/} for $so" >&2; exit 1; }; \
    [ "$(soname "$new")" = "$so" ] || { echo "FATAL: ${new##*/} has SONAME $(soname "$new"), expected $so" >&2; exit 1; }; \
    find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-before; \
    cp "$new" "$stock"; \
    driver=$(readlink -f /opt/rocm/bin/MIOpenDriver); \
    [ "$driver" = /opt/rocm/core-10.2/bin/MIOpenDriver ] || { echo "FATAL: MIOpenDriver resolves to $driver" >&2; exit 1; }; \
    cp /tmp/rebuilt-miopen/bin/MIOpenDriver "$driver"; \
    ldconfig; \
    find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-after; \
    if ! diff /tmp/links-before /tmp/links-after; then echo "FATAL: ldconfig moved links in $lib" >&2; exit 1; fi; \
    resolved=$(readlink -f "$lib/$so"); \
    cmp "$resolved" "$new" || { echo "FATAL: $lib/$so resolves to $resolved, not the rebuilt file" >&2; exit 1; }; \
    twins=$(find / -xdev -type f -name 'libMIOpen.so*' ! -path "$resolved" ! -path '/tmp/rebuilt-miopen/*' 2>/dev/null); \
    [ -z "$twins" ] || { echo "FATAL: other files of the $so family: $twins" >&2; exit 1; }; \
    n=$(find / -xdev -type f -name 'MIOpenDriver' ! -path '/tmp/rebuilt-miopen/*' ! -path '/var/lib/dpkg/alternatives/*' 2>/dev/null | wc -l); \
    [ "$n" -eq 1 ] || { echo "FATAL: $n MIOpenDriver files in the image" >&2; exit 1; }; \
    ldconfig -p | grep -q -F "$so (libc6,x86-64) => $lib/$so" || { echo "FATAL: no ldconfig entry $so in $lib" >&2; exit 1; }; \
    for f in "$resolved" "$driver"; do \
        missing=$(ldd "$f" | grep 'not found' || true); \
        [ -z "$missing" ] || { echo "FATAL: $f: $missing" >&2; exit 1; }; \
    done; \
    loaded=$(ldd "$driver" | awk -v so="$so" '$1 == so {print $3}'); \
    [ "$(readlink -f "$loaded")" = "$resolved" ] || { echo "FATAL: MIOpenDriver loads '$loaded', not $resolved" >&2; exit 1; }; \
    for marker in miopenWinogradF2x3XformIn REDUCE_PROD_WRONG_IDENTITY_PATCH BN_SPATIAL_VARIANT1_UNALIGNED_HW; do \
        grep -a -q -F "$marker" "$resolved" || { echo "FATAL: $resolved lacks $marker" >&2; exit 1; }; \
    done; \
    rm -rf /tmp/rebuilt-miopen /tmp/links-before /tmp/links-after
# PyTorch, torchvision and torchaudio in a Python 3.12 virtual environment, the
# interpreter copied from the build stage. PyTorch's CPU side links OpenBLAS
# and LLVM's OpenMP runtime. Exactly one torch may exist in the image, its HIP
# library must carry a gfx803 code object, and every library it needs must
# resolve to the files above.
RUN apt-get update && apt-get install -y --no-install-recommends libopenblas0 libomp5 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=pytorch-builder /opt/python /opt/python
COPY --from=pytorch-export / /tmp/wheels/
ARG PYTHON_VERSION=3.12.16
ENV VIRTUAL_ENV=/opt/venv
RUN set -eu; \
    /opt/python/cpython-${PYTHON_VERSION}-linux-x86_64-gnu/bin/python3.12 -m venv /opt/venv; \
    /opt/venv/bin/pip install --no-cache-dir /tmp/wheels/*.whl numpy==2.5.4; \
    rm -rf /tmp/wheels; \
    n=$(find / -xdev -path '*/site-packages/torch/__init__.py' 2>/dev/null | wc -l); \
    [ "$n" -eq 1 ] || { echo "FATAL: $n torch packages in the image" >&2; exit 1; }; \
    tl=/opt/venv/lib/python3.12/site-packages/torch/lib; \
    objcopy -O binary --only-section=.hip_fatbin $tl/libtorch_hip.so /tmp/fatbin.bin; \
    targets=$(/opt/rocm/core-10.2/lib/llvm/bin/clang-offload-bundler --list --type=o --input=/tmp/fatbin.bin | grep '^hip-' | sort -u | tr '\n' ' '); \
    rm -f /tmp/fatbin.bin; \
    [ "$targets" = "hip-amdgcn-amd-amdhsa--gfx803 " ] || { echo "FATAL: libtorch_hip.so has device code for '$targets', expected gfx803 only" >&2; exit 1; }; \
    for f in $tl/libtorch_hip.so $tl/libc10_hip.so; do \
        missing=$(ldd "$f" | grep 'not found' || true); \
        [ -z "$missing" ] || { echo "FATAL: $f: $missing" >&2; exit 1; }; \
        for so in librocblas.so.5 libMIOpen.so.1 libamdhip64.so.7; do \
            loaded=$(ldd "$f" | awk -v so="$so" '$1 == so {print $3}'); \
            [ -z "$loaded" ] || [ "$(readlink -f "$loaded")" = "$(readlink -f /opt/rocm/core-10.2/lib/$so)" ] \
                || { echo "FATAL: $f loads $so from $loaded" >&2; exit 1; }; \
        done; \
    done; \
    /opt/venv/bin/python -c "import torch, torchvision, torchaudio; assert torch.version.hip; print('torch', torch.__version__, 'HIP', torch.version.hip, 'torchvision', torchvision.__version__, 'torchaudio', torchaudio.__version__)"; \
    /opt/venv/bin/pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio)==' > /opt/pip-constraints.txt; \
    [ "$(wc -l < /opt/pip-constraints.txt)" -eq 3 ] || { echo "FATAL: constraints: $(cat /opt/pip-constraints.txt)" >&2; exit 1; }
# A package that depends on torch would otherwise let pip or uv replace this
# build with a generic wheel without gfx803 code, silently; pinning the
# installed versions turns that into a resolution error. pip reads
# PIP_CONSTRAINT, uv UV_CONSTRAINT.
ENV PIP_CONSTRAINT=/opt/pip-constraints.txt UV_CONSTRAINT=/opt/pip-constraints.txt
ENV PATH=/opt/venv/bin:$PATH
# PyTorch keeps archs outside hipBLASLt's list on rocBLAS by itself; the
# variable makes rocBLAS the default BLAS backend explicitly.
ENV TORCH_BLAS_PREFER_HIPBLASLT=0
# After every build step above, so that none of them runs with it.
COPY --from=shim-builder /shim-out/ /opt/rocm/core-10.2/lib/
ENV LD_PRELOAD=/opt/rocm/core-10.2/lib/libgfx803_sgemm_shim_batched.so
# This PyTorch has no torch.distributed backend, and accelerate, which
# sd-scripts trains through, still calls into it in a single-process run;
# runtime/python/ holds the start-up modules that answer those calls, each
# explained in its own header. sitecustomize imports them in every Python
# process.
COPY runtime/python/ /opt/gfx803/python/
ENV PYTHONPATH=/opt/gfx803/python
# PyTorch extensions built on this image (pip packages with a HIP extension,
# torch.utils.cpp_extension at run time) take their offload targets from this
# variable, and without it from the cards visible to the build: in a docker
# build there is none, and hipcc then compiles for its own default target,
# which is not gfx803. The build gives no error, and the kernels fail only at
# launch on the card.
ENV PYTORCH_ROCM_ARCH=gfx803
COPY runtime/check-image.sh /opt/gfx803/
COPY patches/llvm/check-codegen-10.2.sh patches/llvm/check-codegen-10.2-remat.ll patches/llvm/check-codegen-10.2-fattn.ll patches/llvm/check-comgr-10.2.sh /opt/gfx803/checks/
RUN /opt/gfx803/check-image.sh
