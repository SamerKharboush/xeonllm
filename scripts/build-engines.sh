#!/bin/zsh
# Builds the inference engines reproducibly:
#   1. Official llama.cpp + AMD patches  -> vendor/llama.cpp/build-static/bin
#   2. whisper.cpp speech-to-text        -> vendor/whisper.cpp/build-static/bin
#
# Usage:
#   ./scripts/build-engines.sh                  # host architecture
#   ARCH=x86_64 ./scripts/build-engines.sh      # cross-compile (CI on arm64 runners)
#   ARCH=universal ./scripts/build-engines.sh   # x86_64 + arm64 fat binaries (experimental)
#   XEON_BUILD_JOBS=N ./scripts/build-engines.sh # compile jobs (default 8: a 24-thread build on the
#                                               # Mac Pro 6,1 coincided with a frozen display card, 2026-11-10)
set -e
cd "$(dirname "$0")/.."
ROOT="$PWD"

LLAMA_COMMIT="${LLAMA_COMMIT:-d81235049384534c167caea52b85a694f6103d14}"   # llama.cpp commit validated against the patches
WHISPER_COMMIT="${WHISPER_COMMIT:-371b5a7561823ab2bb32142d2751e35e7534727b}" # whisper.cpp v1.9.3
SD_COMMIT="${SD_COMMIT:-2f88688}"         # stable-diffusion.cpp commit validated for image gen
ARCH="${ARCH:-$(uname -m)}"
DEPLOYMENT_TARGET="14.0"        # same floor as the app (Package.swift)
if [ "$ARCH" = "universal" ]; then
    # Build each slice separately (ggml has per-arch sources) and lipo them.
    for slice in x86_64 arm64; do
        ARCH="$slice" "$0"
        for dir in vendor/llama.cpp vendor/whisper.cpp; do
            [ -d "$dir/build-static/bin" ] || continue
            for tool in llama-server llama-bench llama-perplexity whisper-cli whisper-server; do
                mv "$dir/build-static/bin/$tool" "$dir/build-static/bin/$tool.$slice" 2>/dev/null || true
            done
        done
    done
    for dir in vendor/llama.cpp vendor/whisper.cpp; do
        [ -d "$dir/build-static/bin" ] || continue
        for tool in llama-server llama-bench llama-perplexity whisper-cli whisper-server; do
            if [ -f "$dir/build-static/bin/$tool.x86_64" ] && [ -f "$dir/build-static/bin/$tool.arm64" ]; then
                lipo -create -output "$dir/build-static/bin/$tool" \
                    "$dir/build-static/bin/$tool.x86_64" "$dir/build-static/bin/$tool.arm64"
                rm "$dir/build-static/bin/$tool".{x86_64,arm64}
            fi
        done
    done
    echo "universal engines ready"
    exit 0
fi

# The shaders are always embedded, but compiling them at launch costs tens of seconds, so a
# precompiled default.metallib ships alongside and device.m prefers it on matching GPUs.
# Building it needs the Metal Toolchain from full Xcode, downloaded below if missing.
if [ -z "${DEVELOPER_DIR:-}" ] && [ -d /Applications/Xcode.app ]; then
    export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi
if ! xcrun metal -v >/dev/null 2>&1 || ! xcrun -f metallib >/dev/null 2>&1; then
    xcodebuild -downloadComponent MetalToolchain >/dev/null 2>&1 || true
fi
resolve_metal_toolchain() {
    # Resolve the demand-mounted toolchain before each shader build.
    xcrun metal -v >/dev/null 2>&1 || return 1
    METAL_COMPILER="$(xcrun -f metal 2>/dev/null)" || return 1
    METALLIB_COMPILER="$(xcrun -f metallib 2>/dev/null)" || return 1
    [ -x "$METAL_COMPILER" ] && [ -x "$METALLIB_COMPILER" ]
}

if resolve_metal_toolchain; then
    METAL_PRECOMPILE=1
    echo "Metal compiler available — will precompile default.metallib (fast model load)"
else
    METAL_PRECOMPILE=0
    echo "Metal compiler unavailable — embedded source only (slower first load)"
fi

# Stamped into the binaries so a log identifies the XeonLLM build, not just the
# upstream commit (which is unchanged across releases that only touch the patch).
XEON_VERSION="$(tr -d '[:space:]' < "$(dirname "$0")/../VERSION")"

# CMAKE_CXX_FLAGS lives in the build cache, so a VERSION bump with no configure leaves the
# previous -DXEON_VERSION on every object CMake recompiles. beta.5 shipped reporting beta.4
# exactly this way. Rewrite the cached flag from VERSION before every build.
sync_xeon_version() {
    local dir="$1"
    local cache="$dir/CMakeCache.txt"
    [ -f "$cache" ] || return 0
    local want="-DXEON_VERSION=$XEON_VERSION"
    local cur
    cur=$(sed -n 's/^CMAKE_CXX_FLAGS:STRING=//p' "$cache")
    if [ "$cur" != "$want" ]; then
        echo "version stamp stale in $dir ('$cur' -> '$want'); reconfiguring"
        cmake -B "$dir" -DCMAKE_CXX_FLAGS="$want" >/dev/null
    fi
}

# A binary that names another version is a release blocker, not a warning: it cannot be
# told apart from an older engine in a log.
check_xeon_version() {
    local bin="$1"
    [ -x "$bin" ] || return 0
    if ! strings "$bin" | grep -Fqx "$XEON_VERSION"; then
        echo "BUILD CHECK FAILED: $bin does not carry the version string '$XEON_VERSION' from VERSION"
        exit 1
    fi
}

# CI runners drop DNS or reset a transfer now and then, and a release build should not lose
# minutes of compilation to it, so every networked git operation retries with backoff.
retry_git() {
    local attempt=1
    local max_attempts=4
    local delay

    while ! "$@"; do
        if [ "$attempt" -ge "$max_attempts" ]; then
            echo "ERROR: git operation failed after $max_attempts attempts: $*" >&2
            return 1
        fi
        delay=$((attempt * 10))
        echo "Git network operation failed (attempt $attempt/$max_attempts); retrying in ${delay}s..." >&2
        sleep "$delay"
        attempt=$((attempt + 1))
    done
}

# A build-static left from before a system or Command Line Tools update keeps the old SDK and
# compiler paths in its cache, and cmake never re-detects them: the link then fails with
# "library 'System' not found". Drop such a cache so the next configure starts clean.
reset_stale_cmake_cache() {
    local cache="$1/CMakeCache.txt" key cached
    [ -f "$cache" ] || return 0
    for key in CMAKE_OSX_SYSROOT CMAKE_C_COMPILER CMAKE_CXX_COMPILER; do
        cached=$(sed -n "s/^$key:[A-Z]*=//p" "$cache")
        if [ -n "$cached" ] && [ "${cached#/}" != "$cached" ] && [ ! -e "$cached" ]; then
            echo "stale cmake cache in $1 ($key -> $cached); reconfiguring"
            rm -rf "$cache" "$1/CMakeFiles"
            return 0
        fi
    done
}

CMAKE_FLAGS=(
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_SHARED_LIBS=OFF
    -DGGML_METAL=ON
    -DGGML_METAL_EMBED_LIBRARY=ON
    # NOTE: -DGGML_METAL_MGPU=ON was here from 2650d68 and has been removed. No source
    # file, no patch and no cmake option in llama.cpp reads it; cmake cached it as
    # UNINITIALIZED and it compiled nothing. The multi-GPU meta backend is built because
    # ggml-backend-meta.cpp is in ggml's source list unconditionally, not because of any
    # flag. Do not re-add it without a gate in the tree that actually reads it.
    # Compile the experimental MoE cache into the bundled engine. It remains
    # inert unless the app explicitly sets XEON_MOE_MODE at process launch.
    -DXEON_ENABLE_DYNAMIC_MOE=ON
    -DGGML_NATIVE=OFF
    -DCMAKE_OSX_ARCHITECTURES="$ARCH"
    # cmake defaults it to the build host, so a macos-26 runner emits binaries dyld
    # refuses to start on older systems
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
    -DCMAKE_CXX_FLAGS="-DXEON_VERSION=$XEON_VERSION"
    # The server binds to localhost only; skip OpenSSL so static cross-builds
    # don't pick up host-arch Homebrew libraries on CI runners.
    -DLLAMA_OPENSSL=OFF
)

# pin every ISA flag in both variants: with GGML_NATIVE=OFF ggml's defaults follow the build
# host, an arm64 runner cross-building x86_64 does not count as cross-compiling, and a flag left
# out keeps whatever the previous variant cached in build-static. XEON_NO_AVX2=1 is the SSE4.2
# baseline for pre-AVX Xeons. XEON_AVX1=1 is the middle variant for AVX-but-no-AVX2 chips
# (e.g. Ivy Bridge Xeon E5-2697 v2): AVX+F16C on, AVX2/FMA/BMI2 off (FMA needs AVX2).
ISA_FLAGS=()

# Default to the build host's own ISA. The full-AVX2 variant SIGILLs on an AVX1-only Xeon, so
# building without env vars on the target machine produced a binary that died on its first
# instruction -- the same defect class as shipping a "no-avx2" build compiled with AVX2. Only
# auto-detect for a native build; a cross-build's host says nothing about the target.
if [ "$ARCH" = "x86_64" ] && [ "$(uname -m)" = "x86_64" ] \
   && [ -z "${XEON_AVX1:-}" ] && [ -z "${XEON_NO_AVX2:-}" ] \
   && ! sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -q AVX2; then
    XEON_AVX1=1
fi

if [ "$ARCH" = "x86_64" ]; then
    if [ -n "${XEON_AVX1:-}" ]; then
        ISA_FLAGS=(-DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF
                   -DGGML_F16C=ON -DGGML_BMI2=OFF -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF)
    elif [ -z "${XEON_NO_AVX2:-}" ]; then
        ISA_FLAGS=(-DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON
                   -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF)
    else
        ISA_FLAGS=(-DGGML_SSE42=ON -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF
                   -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF)
    fi
    CMAKE_FLAGS+=("${ISA_FLAGS[@]}")
fi

build_engine() {
    local vendor="$1" ref="$2" fetch_ref="$3"
    shift 3
    local patches=("$@")

    if [ ! -d "$vendor/.git" ]; then
        retry_git git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$vendor"
    fi
    cd "$vendor"
    retry_git git fetch origin "$fetch_ref" 2>/dev/null || retry_git git fetch origin
    git checkout -qf "$ref"
    git checkout -- . 2>/dev/null || true
    # files a patch creates are untracked, so the checkout above leaves them behind
    # and the next apply fails; build dirs are gitignored and survive this
    git clean -qfd 2>/dev/null || true

    for patch in "${patches[@]}"; do
        git apply "$patch"
        echo "applied ${patch#$ROOT/patches/}"
    done

    reset_stale_cmake_cache build-static
    sync_xeon_version build-static
    cmake -B build-static "${CMAKE_FLAGS[@]}"
    cmake --build build-static --config Release -j "${XEON_BUILD_JOBS:-8}" -t llama-server llama-bench llama-cli llama-perplexity test-backend-ops
    check_xeon_version build-static/bin/llama-server
    check_xeon_version build-static/bin/llama-bench

    # One library per kernel source, with the same defines the runtime would use on an Intel/AMD
    # GPU. They cannot be linked into one metallib: the sources share helper names.
    local embed_dir="build-static/ggml/src/ggml-metal/autogenerated"
    if [ "$METAL_PRECOMPILE" = 1 ] && [ -n "$(echo $embed_dir/ggml-metal-embed-*.metal(N))" ]; then
        local kernels="build-static/bin/kernels"
        rm -rf "$kernels"
        mkdir -p "$kernels"
        local ok=1
        if resolve_metal_toolchain; then
            for src in $embed_dir/ggml-metal-embed-*.metal; do
                local name="${${src:t:r}#ggml-metal-embed-}"
                "$METAL_COMPILER" -O3 -mmacosx-version-min=14.0 -std=metal3.1 \
                    -DGGML_METAL_EMBED_LIBRARY -DGGML_METAL_HAS_BF16 \
                    -I ggml/src -I ggml/src/ggml-metal \
                    -c "$src" -o "$kernels/$name.air" &&
                "$METALLIB_COMPILER" "$kernels/$name.air" -o "$kernels/$name.metallib" || { ok=0; break; }
                # the engine loads a library only if its source matches the one embedded in the binary
                echo "$name $(shasum -a 256 "$src" | cut -d' ' -f1)" >> "$kernels/fingerprint"
            done
        else
            ok=0
        fi
        rm -f "$kernels"/*.air
        if [ "$ok" = 1 ]; then
            echo "precompiled $(ls "$kernels" | wc -l | tr -d ' ') metal libraries ($(du -sh "$kernels" | cut -f1))"
        else
            rm -rf "$kernels"
            echo "WARNING: metallib precompile failed — falling back to runtime compile"
            # Avoid repeating a failed optional precompile.
            METAL_PRECOMPILE=0
        fi
    fi

    # A build that cannot run on the machine that just produced it fails here, not at benchmark
    # time. Both halves are needed: the scan is a flag over the whole __TEXT, the execution check
    # is the verdict. The scan pattern is AVX2/FMA mnemonics only -- it deliberately does not try
    # to be a complete ISA decoder, so a clean scan is not proof of anything on its own.
    if [ "$ARCH" = "x86_64" ] && [ "$(uname -m)" = "x86_64" ]; then
        local eserver="$PWD/build-static/bin/llama-server"
        if [ -x "$eserver" ]; then
            if ! "$eserver" --version >/dev/null 2>&1; then
                echo "BUILD CHECK FAILED: $eserver does not execute on this host"
                echo "  the AVX2 variant SIGILLs on an AVX1-only CPU; use XEON_AVX1=1 or XEON_NO_AVX2=1"
                exit 1
            fi
            if ! sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -q AVX2; then
                local hits
                hits=$(otool -tvV "$eserver" 2>/dev/null \
                    | grep -cE '\bv(permps|permd|permq|permpd|pbroadcast[a-z]*|inserti128|extracti128|psllvd|psrlvd|psravd|pblendd|fmadd|fmsub|fnmadd|fnmsub)[a-z0-9]*\b' || true)
                if [ "${hits:-0}" -gt 0 ]; then
                    echo "BUILD CHECK FAILED: $hits AVX2/FMA instructions in a build for a host without AVX2"
                    exit 1
                fi
                echo "build check: runs on this host, 0 AVX2/FMA mnemonics"
            fi
        fi
    fi

    echo "engine ready at $PWD/build-static/bin (arch: $ARCH)"
    cd "$ROOT"
}

build_whisper_engine() {
    local vendor="vendor/whisper.cpp"
    if [ ! -d "$vendor/.git" ]; then
        retry_git git clone --filter=blob:none https://github.com/ggml-org/whisper.cpp "$vendor"
    fi
    cd "$vendor"
    retry_git git fetch origin "$WHISPER_COMMIT" 2>/dev/null || retry_git git fetch origin
    git checkout -qf "$WHISPER_COMMIT"
    git checkout -- . 2>/dev/null || true
    git clean -qfd 2>/dev/null || true

    # Reuse the shared AMD Metal series before applying Whisper-specific patches. It lives
    # apart from patches/llama because upstream split ggml-metal.metal into kernels/, and this
    # engine is pinned to a commit from before that split.
    for patch in "$ROOT"/patches/shared-metal/0001-*.patch; do
        [ -f "$patch" ] || continue
        git apply --include='ggml/src/ggml-metal/**' "$patch"
        echo "applied ${patch#$ROOT/patches/}"
    done
    for patch in "$ROOT"/patches/whisper/*.patch; do
        [ -f "$patch" ] || continue
        git apply "$patch"
        echo "applied ${patch#$ROOT/patches/}"
    done

    local isa=("${ISA_FLAGS[@]}")
    reset_stale_cmake_cache build-static
    cmake -B build-static \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DWHISPER_BUILD_TESTS=OFF \
        -DWHISPER_BUILD_SERVER=ON \
        -DWHISPER_BUILD_EXAMPLES=ON \
        -DWHISPER_BUILD_IS_DEV=OFF \
        -DGGML_METAL=ON \
        -DGGML_METAL_EMBED_LIBRARY=ON \
        -DGGML_NATIVE=OFF \
        "${isa[@]}" \
        -DCMAKE_OSX_ARCHITECTURES="$ARCH" \
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
    cmake --build build-static --config Release -j "${XEON_BUILD_JOBS:-8}" -t whisper-cli whisper-server

    # Precompile Metal shaders for first use.
    local merged="build-static/ggml/src/ggml-metal/autogenerated/ggml-metal-embed.metal"
    if [ "$METAL_PRECOMPILE" = 1 ] && [ -f "$merged" ]; then
        if resolve_metal_toolchain && "$METAL_COMPILER" -O3 -mmacosx-version-min=14.0 -std=metal3.1 \
                -DGGML_METAL_EMBED_LIBRARY -DGGML_METAL_HAS_BF16 \
                -I ggml/src -I ggml/src/ggml-metal \
                -c "$merged" -o build-static/bin/ggml-metal.air &&
           "$METALLIB_COMPILER" build-static/bin/ggml-metal.air \
                -o build-static/bin/default.metallib; then
            rm -f build-static/bin/ggml-metal.air
            echo "precompiled default.metallib for speech engine"
        else
            rm -f build-static/bin/ggml-metal.air build-static/bin/default.metallib
            echo "WARNING: speech metallib precompile failed — using embedded source" >&2
            METAL_PRECOMPILE=0
        fi
    fi
    echo "speech-to-text engine ready at $PWD/build-static/bin (arch: $ARCH)"
    cd "$ROOT"
}

# stable-diffusion.cpp shares the ggml/Metal stack, so it takes the ggml-metal hunks of the
# 0001 series and nothing else; the llama half has no counterpart here.
build_image_engine() {
    local vendor="vendor/stable-diffusion.cpp"
    # `git clone --recursive` stalls on the ggml submodule fetch on flaky links;
    # clone the main repo, then init the submodule separately, both abort-and-retry
    # on a stalled transfer instead of hanging.
    if [ ! -d "$vendor/.git" ]; then
        retry_git env GIT_HTTP_LOW_SPEED_LIMIT=2000 GIT_HTTP_LOW_SPEED_TIME=30 \
            git clone https://github.com/leejet/stable-diffusion.cpp "$vendor"
    fi
    cd "$vendor"
    retry_git git fetch origin
    # the previous build left the patches in both working trees; a bump that moves the
    # submodule cannot check the new commit out over them, so revert before switching
    git -C ggml checkout -- . 2>/dev/null || true
    git checkout -- . 2>/dev/null || true
    git checkout -qf "$SD_COMMIT"
    git submodule sync --recursive
    retry_git env GIT_HTTP_LOW_SPEED_LIMIT=2000 GIT_HTTP_LOW_SPEED_TIME=30 \
        git submodule update --init --recursive
    git checkout -- . 2>/dev/null || true
    git -C ggml checkout -- . 2>/dev/null || true

    # impl.h needs -C2: this engine's decode N_R0/N_SG block differs from llama.cpp's, so a -U5
    # hunk finds no match. Safe only because every define it edits is unique, asserted below.
    # The 0001-* series in patches/shared-metal is the Metal backend for the engines pinned
    # before upstream split ggml-metal.metal into kernels/, and is applied here **unchanged**.
    # This ggml is older still, and exactly four hunks cannot land on it; they are applied from
    # patches/image/0002 in their adapted form.
    # If that set ever changes, the build stops instead of shipping a backend missing a hunk.
    local expected_rejects="ggml-metal-device.cpp.rej ggml-metal-device.m.rej ggml-metal.cpp.rej ggml-metal.metal.rej"
    for shared in "$ROOT"/patches/shared-metal/0001-*.patch; do
        git apply --reject --exclude='ggml/src/ggml-metal/ggml-metal-impl.h' \
                  --include='ggml/src/ggml-metal/*' -p1 "$shared" >/dev/null 2>&1 || true
    done
    local got_rejects
    got_rejects=$(find ggml/src/ggml-metal -name '*.rej' -exec basename {} \; | sort -u | tr '\n' ' ')
    got_rejects="${got_rejects% }"
    if [ "$got_rejects" != "$expected_rejects" ]; then
        echo "ERROR: the shared Metal series no longer diverges where patches/image/0002 expects." >&2
        echo "  expected rejects: $expected_rejects" >&2
        echo "  got:              $got_rejects" >&2
        echo "  inspect the .rej files, then update patches/image/0002-image-metal-divergent-hunks.patch" >&2
        exit 1
    fi
    find ggml/src/ggml-metal \( -name '*.rej' -o -name '*.orig' \) -delete
    git apply --include='ggml/src/ggml-metal/*' -p1 \
              "$ROOT/patches/image/0002-image-metal-divergent-hunks.patch"
    git apply --include='ggml/src/ggml-metal/ggml-metal-impl.h' -C2 -p1 \
              "$ROOT/patches/shared-metal/0001-7-metal-backend-host.patch"
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0003-image-metal-ncb.patch"
    # sd.cpp core (outside the ggml submodule): per-op CPU fallback for wave64.
    git apply -p1 "$ROOT/patches/image/0004-image-cpu-fallback-sched.patch"
    git apply -p1 "$ROOT/patches/image/0008-image-ext-wave64.patch"
    # after 0008: both edit ggml-metal.metal and ggml-metal-ops.cpp, and 0021 was
    # generated on top of it. Without a Metal im2col_3d, ggml_conv_3d falls back to
    # the direct 3D convolution, slow enough that the Wan VAE trips the watchdog.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0021-image-metal-im2col-3d.patch"
    # UNet head sizes for the AMD flash-attention kernels: SD 1.5 builds a 2.7 GB score
    # matrix at 768 and does not fit at all at 1024 without them. Image-side copy because
    # this engine's .metal spells the wave64 instantiation macro differently.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0047-image-fa-unet-heads.patch"
    # Release diffusion weights before video decoding.
    git apply -p1 "$ROOT/patches/image/0049-image-free-diffusion-before-video-decode.patch"
    # Yield between VAE tiles to keep the desktop responsive.
    git apply -p1 "$ROOT/patches/image/0050-image-vae-tile-yield.patch"
    # Read tensors with pread: stdio refills 4 KiB at a time and the load ran at a tenth
    # of what the disk gives.
    git apply -p1 "$ROOT/patches/image/0051-image-loader-pread.patch"
    # Convert bf16 weights on load when the device has no bfloat: the Metal backend
    # rejects every op that touches them, and a weight already placed in the device
    # buffer aborts the load instead of falling back.
    git apply -p1 "$ROOT/patches/image/0052-image-bf16-promote-without-bfloat.patch"
    # Cast an f16 weight to f32 before adding a LoRA diff: the diff is f32, Metal wants both
    # operands in one type, and a weight in private VRAM cannot fall back to the CPU for the add.
    git apply -p1 "$ROOT/patches/image/0053-image-lora-f16-weight-cast.patch"
    # Report free VRAM from what this backend holds: the AMD driver's own figure counts
    # buffers it has not reclaimed yet, and the engine then refuses work that fits.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0055-image-metal-live-vram-report.patch"
    # Half partials as an opt-in: float stays the default because some models overflow half,
    # and the app sets XEON_MM_ACC_HALF only for the models checked with it.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0056-image-metal-half-partials.patch"
    # Qwen-Image 2.1 runs its fused gate/up projection through one SwiGLU instead of copying
    # both halves out first; XEON_QWEN21_SWIGLU_DISABLE restores the split graph.
    git apply -p1 "$ROOT/patches/image/0057-image-qwen21-fused-swiglu.patch"
    # A fully contiguous copy runs as one flat range instead of rebuilding a 4-D index per
    # element; same port as the speech engine's 0028.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0058-image-metal-cpy-contiguous.patch"
    # Qwen-Image 2.1 rotates q and k straight from its cos/sin table in one kernel, with a CPU
    # twin for the fallback; XEON_QWEN21_ROPE_TABLE_DISABLE restores the generic graph.
    git apply -p1 "$ROOT/patches/image/0059-image-qwen21-rope-table.patch"
    # The cached prefix and the new keys meet in F16, the type flash attention reads.
    git apply -p1 "$ROOT/patches/image/0060-image-qwen21-prefix-f16.patch"
    # The down projection takes its input in F16, which its tile loader rounds to anyway.
    git apply -p1 "$ROOT/patches/image/0061-image-qwen21-down-f16.patch"
    # The q/k/v, output and gate/up projections take F16 inputs too, and the modulation skips
    # a whole-tensor slice copy when there is no cached prefix.
    git apply -p1 "$ROOT/patches/image/0062-image-qwen21-f16-inputs.patch"
    # Flash attention reads Qwen-Image 2.1's F16 values through a permuted view instead of a copy.
    git apply -p1 "$ROOT/patches/image/0063-image-qwen21-v-view.patch"
    # 2D im2col runs one threadgroup per output pixel, like im2col_3d, instead of a few threads
    # per channel, and 3x3 kernels stage their input rows to write each pixel in wide stores;
    # XEON_IM2COL_PX_DISABLE and XEON_IM2COL_TILE_DISABLE restore the older dispatches.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0064-image-metal-im2col.patch"
    # A copy that swaps two contiguous blocks of dims (the Wan VAE's channel-first norm) goes
    # through 32x32 tiles; XEON_CPY_TRANSPOSE_DISABLE restores the generic copy.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0065-image-metal-cpy-transpose.patch"
    # Diffusion attention (f16 K/V, no mask) runs a prefill kernel without the mask paths;
    # XEON_FA_NOMASK_DISABLE restores pf_amd.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0066-image-metal-fa-nomask.patch"
    # Large matrix products walk their tiles in bands of src1 that stay in the cache;
    # XEON_MM_BAND_MB=0 restores the plain order.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0067-image-metal-mm-band.patch"
    # A graph on a discrete card runs in buffers of at most 8 nodes (up to 4096 buffers) instead of
    # at most 9 seconds-long ones; XEON_MTL_MAX_NODES_PER_CB=0 restores the old split.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0068-image-metal-bounded-command-buffers.patch"
    # The largest buffer's ops show in XEON_MTL_CB_STATS; XEON_SD_FA_QCHUNK / FA_MAX_GMAC, CONV_MAX_GMAC and
    # LINEAR_MAX_GMAC split a single heavy attention, convolution or linear layer into several nodes
    # (ticket 39; off when unset).
    git apply -p1 "$ROOT/patches/image/0069-image-split-heavy-kernels-and-op-stats.patch"
    # A flash-attention kernel the driver refuses (head 128 on a D700) falls back to the tile kernel
    # instead of crashing sd-cli (ticket 39).
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0070-image-metal-fa-refused-kernel-fallback.patch"
    echo "applied ggml-metal hunks of 0001 + 0003 + core fallback 0004 + ext wave64 0008 to stable-diffusion.cpp"

    # This ggml is on a different commit, so an ambiguous hunk can land on the wrong
    # function and still exit 0. Patch context is -U5 to avoid it; assert it anyway.
    local metal="ggml/src/ggml-metal/ggml-metal.metal"
    if ! awk '/^kernel void kernel_cumsum_blk\(/,/\{$/' "$metal" | grep -q 'sgptg\[\[threads_per_simdgroup\]\]'; then
        echo "ERROR: patch 0001 landed wrong in $metal (kernel_cumsum_blk lost its sgptg parameter)" >&2
        exit 1
    fi
    # the reduced-context pass above must still land the fields the AMD kernels read
    local impl="ggml/src/ggml-metal/ggml-metal-impl.h"
    if ! awk '/ggml_metal_kargs_flash_attn_ext_vec;/{exit} {print}' "$impl" | grep -q 'int32_t  has_mask;'; then
        echo "ERROR: patch 0001 landed wrong in $impl (flash_attn_ext_vec lost has_mask)" >&2
        exit 1
    fi

    local isa=("${ISA_FLAGS[@]}")
    reset_stale_cmake_cache build-static
    cmake -B build-static \
        -DCMAKE_BUILD_TYPE=Release \
        -DSD_METAL=ON \
        -DGGML_METAL_EMBED_LIBRARY=ON \
        -DGGML_NATIVE=OFF \
        "${isa[@]}" \
        -DCMAKE_OSX_ARCHITECTURES="$ARCH" \
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
    cmake --build build-static --config Release -j "${XEON_BUILD_JOBS:-8}" -t sd-cli

    local merged="build-static/ggml/src/ggml-metal/autogenerated/ggml-metal-embed.metal"
    if [ "$METAL_PRECOMPILE" = 1 ] && [ -f "$merged" ]; then
        if resolve_metal_toolchain && "$METAL_COMPILER" -O3 -mmacosx-version-min=14.0 -std=metal3.1 \
                -DGGML_METAL_EMBED_LIBRARY -DGGML_METAL_HAS_BF16 \
                -I ggml/src -I ggml/src/ggml-metal \
                -c "$merged" -o build-static/bin/ggml-metal.air &&
           "$METALLIB_COMPILER" build-static/bin/ggml-metal.air \
                -o build-static/bin/default.metallib; then
            rm -f build-static/bin/ggml-metal.air
            echo "precompiled default.metallib for image engine"
        else
            rm -f build-static/bin/ggml-metal.air build-static/bin/default.metallib
            # Embedded source remains available for runtime compilation.
            echo "WARNING: image metallib precompile failed — using embedded source" >&2
            METAL_PRECOMPILE=0
        fi
    fi
    echo "image engine ready at $PWD/build-static/bin (arch: $ARCH)"
    cd "$ROOT"
}

# Patches live in patches/<engine>/<area>/, and the numeric prefix is the apply order across
# every area, so ordering stays global while each area can be regenerated on its own.
patch_series() {
    find "$ROOT/patches/$1" -name '*.patch' -print |
        awk -F/ '{print $NF"\t"$0}' | sort | cut -f2-
}

# 1. Official engine (skip with SKIP_LLAMA=1 when iterating on the image engine)
if [ -z "$SKIP_LLAMA" ]; then
build_engine vendor/llama.cpp "$LLAMA_COMMIT" "$LLAMA_COMMIT" ${(f)"$(patch_series llama)"}
fi

# 2. Speech-to-text engine (skip with SKIP_WHISPER=1)
if [ -z "$SKIP_WHISPER" ]; then
    build_whisper_engine
fi


# 3. Image engine (stable-diffusion.cpp; skip with SKIP_IMAGE=1)
if [ -z "$SKIP_IMAGE" ]; then
    build_image_engine
fi
