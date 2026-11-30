# syntax=docker/dockerfile:1
# Polaris / gfx803 base image on ROCm 10.2.
#
# ROCm 10.2's ROCR-Runtime cannot run a gfx803 card as shipped: it drops every
# GPU whose KFD doorbell type is 0 or 1, which is what Polaris reports; it no
# longer maps a GFX7/8 AQL ring the way KFD requires, so no queue larger than
# 64 packets can be created; and it advertises images on gfx803 that its image
# code cannot serve, so HIP rejects the card. libhsa-runtime64 is rebuilt here
# with patches/rocr/. CLR (libamdhip64, libhiprtc, libhiprtc-builtins) is
# rebuilt with patches/clr/, because the gfx8 command processor does not keep
# the shader caches coherent between dispatches. ockl.bc is rebuilt with
# patches/device-libs/, because device printf and assert() hang on gfx8
# without it. The AMDGPU code generator (libLLVM.so, its static archive, and
# libamd_comgr with its embedded device libraries) is rebuilt with
# patches/llvm/, because LLVM generates wrong gfx8 code for non-inlined
# functions that need implicit kernel arguments, for generic accesses that
# land in LDS, for dynamic LDS reached through wider types, and for saturating
# adds with a literal. The reasons are in the patch headers. Every other
# library is the base image's own. gfx803 has no HIP image or texture objects
# with this runtime.
#
# Build, from the repository root:
#   docker build -t rocm-gfx803:rocm10.2-a3 -f Dockerfile .
# Pinned by digest as well as tag: AMD can re-push a tag, and a moved base
# changes every stage below.
ARG BASE_IMAGE=rocm/dev-ubuntu-26.04:10.2.0-full@sha256:818e7a795c091e5b5334bd309566b0b70d6ef274d8133d081a75a7fbc1100fab
# The machine that builds the image also runs other GPU work whose speed is
# measured; the CLR build takes this many parallel jobs, and the LLVM build
# LLVM_PARALLEL_LEVEL (at most 14). At 4 the LLVM stage takes hours; pass a
# larger value with --build-arg when the machine is free.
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

FROM ${BASE_IMAGE}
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
COPY patches/llvm/check-codegen-10.2.sh patches/llvm/check-comgr-10.2.sh /tmp/llvm-checks/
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
