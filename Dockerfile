# syntax=docker/dockerfile:1
# Polaris / gfx803 base image on ROCm 10.2.
#
# ROCm 10.2's ROCR-Runtime cannot run a gfx803 card as shipped: it drops every
# GPU whose KFD doorbell type is 0 or 1, which is what Polaris reports; it no
# longer maps a GFX7/8 AQL ring the way KFD requires, so no queue larger than
# 64 packets can be created; and it advertises images on gfx803 that its image
# code cannot serve, so HIP rejects the card. libhsa-runtime64 is rebuilt here
# with patches/rocr/; the reasons are in the patch headers. CLR, the compiler
# and every other library are the base image's own. gfx803 has no HIP image or
# texture objects with this runtime.
#
# Build, from the repository root:
#   docker build -t rocm-gfx803:rocm10.2-a1 -f Dockerfile .
# Pinned by digest as well as tag: AMD can re-push a tag, and a moved base
# changes every stage below.
ARG BASE_IMAGE=rocm/dev-ubuntu-26.04:10.2.0-full@sha256:818e7a795c091e5b5334bd309566b0b70d6ef274d8133d081a75a7fbc1100fab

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

FROM ${BASE_IMAGE}
# /opt/rocm/lib is a chain of symlinks (alternatives) to core-10.2/lib, and a
# wildcard copy through a symlinked directory can silently match nothing, so
# files go to the real directory by name.
COPY --from=rocr-export / /tmp/rocr/
# A stock file that shares the SONAME of a rebuilt one lets ldconfig pick
# either, so every regular file with that SONAME goes before the rebuilt one
# comes in. Afterwards the SONAME link must resolve to the rebuilt file, and
# ldconfig must not have moved any other link in the directory.
RUN set -eu; \
    lib=/opt/rocm/core-10.2/lib; \
    soname() { readelf -d "$1" | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }; \
    for new in /tmp/rocr/*; do \
        so=$(soname "$new"); \
        if [ -z "$so" ]; then echo "FATAL: $new has no SONAME" >&2; exit 1; fi; \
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
    for new in /tmp/rocr/*; do \
        so=$(soname "$new"); \
        resolved=$(readlink -f "$lib/$so"); \
        if ! cmp "$new" "$resolved"; then echo "FATAL: $lib/$so resolves to $resolved, not the rebuilt file" >&2; exit 1; fi; \
        n=$(find "$lib" -maxdepth 1 -type f -name "${so%%.so*}.so*" | wc -l); \
        if [ "$n" -ne 1 ]; then echo "FATAL: $n files of the $so family in $lib" >&2; exit 1; fi; \
        if ! ldconfig -p | grep -q -F "$so (libc6,x86-64) => $lib/$so"; then echo "FATAL: no ldconfig entry $so in $lib" >&2; exit 1; fi; \
    done; \
    resolved=$(readlink -f "$lib/libhsa-runtime64.so.1"); \
    grep -a -q -F '(only types 0, 1 and 2 are supported)' "$resolved" \
        || { echo "FATAL: $resolved lacks the legacy doorbell patch" >&2; exit 1; }; \
    grep -a -q -F 'GFX7/8 AQL ring buffers must be double-mapped system memory' "$resolved" \
        || { echo "FATAL: $resolved lacks the double-mapped ring patch" >&2; exit 1; }; \
    grep -a -q -F 'Image support unavailable for GPU agent' "$resolved" \
        || { echo "FATAL: $resolved lacks the image support patch" >&2; exit 1; }; \
    rm -rf /tmp/rocr /tmp/links-before /tmp/links-after
