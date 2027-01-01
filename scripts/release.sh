#!/usr/bin/env bash
set -euo pipefail

toolchain_version='0.18.0-dev.92+1e1964473'
linux_target='x86_64-linux-musl'
linux_cpu='x86_64_v3'
linux_toolchain_sha256='3d59a8b9ac5ed3c1a046e550f35b5fb89cb5cd5ebf177cdf1ca00ad8150994e1'
linux_dist="zig-nvptx-$linux_target-$linux_cpu"

macos_target='aarch64-macos-none'
macos_cpu='apple_m1'
macos_toolchain_sha256='5daddeaad6e135ae4bd09d6c2b4c5a30873b58d10671c13fb8ac1af246df05e6'
macos_dist="zig-nvptx-$macos_target-$macos_cpu"

checkout_compiler() {
    git init compiler-source
    git -C compiler-source remote add origin https://forge.bc3.moe/bob/zig-nvptx.git
    git -C compiler-source fetch --depth=1 origin "$SOURCE_REVISION"
    git -C compiler-source checkout --detach FETCH_HEAD
    test "$(git -C compiler-source rev-parse HEAD)" = "$SOURCE_REVISION"
}

download_toolchain() {
    local target=$1 checksum=$2
    local name="zig+llvm+lld+clang-$target-$toolchain_version"
    if [[ -d "$RUNNER_TEMP/$name/lib" ]]; then
        echo "Using cached toolchain: $name"
        return 0
    fi
    curl --fail --location --retry 3 --silent --show-error \
        --output "$RUNNER_TEMP/$name.tar.xz" \
        "https://ziglang.org/deps/$name.tar.xz"
    echo "$checksum  $RUNNER_TEMP/$name.tar.xz" | shasum -a 256 -c -
    tar -xf "$RUNNER_TEMP/$name.tar.xz" -C "$RUNNER_TEMP"
    rm "$RUNNER_TEMP/$name.tar.xz"
}

host_zig_key() {
    local host_zig="$RUNNER_TEMP/host-zig/zig"
    if [[ ! -x "$host_zig" ]]; then
        echo "none"
        return 0
    fi
    local version
    version=$("$host_zig" version)
    printf '%s\n' "${version//[^A-Za-z0-9._-]/-}"
}

emit_host_zig_key() {
    local key
    key=$(host_zig_key)
    echo "host_zig_key=$key"
    if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
        echo "host_zig_key=$key" >> "$GITHUB_OUTPUT"
    fi
}

ensure_host_zig() {
    local host_dir="$RUNNER_TEMP/host-zig"
    if [[ -x "$host_dir/zig" && -f "$host_dir/lib/std/std.zig" ]]; then
        echo "Using cached host zig: $("$host_dir/zig" version)"
        return 0
    fi
    if [[ -z "${GH_REPO:-}" ]]; then
        return 0
    fi
    local tag
    tag=$(gh api "repos/$GH_REPO/releases?per_page=10" \
        --jq "[.[] | select(.draft | not) | select(.assets | any(.name == \"$linux_dist.tar.xz\"))][0].tag_name // empty") || true
    if [[ -z "$tag" ]]; then
        echo "No previous Linux release found to seed host zig."
        return 0
    fi
    echo "Seeding host zig from release $tag"
    local archive="$RUNNER_TEMP/seed-host-zig.tar.xz"
    local unpack="$RUNNER_TEMP/seed-host-zig"
    rm -rf "$archive" "$unpack" "$host_dir"
    mkdir -p "$unpack"
    if gh release download "$tag" --repo "$GH_REPO" --pattern "$linux_dist.tar.xz" --output "$archive"; then
        tar -xf "$archive" -C "$unpack"
        rm -f "$archive"
        mv "$unpack/$linux_dist" "$host_dir"
        rm -rf "$unpack"
        test -x "$host_dir/zig"
        echo "Seeded host zig: $("$host_dir/zig" version)"
    else
        echo "::warning::Failed to download seed release $tag; will bootstrap via CMake if needed."
        rm -rf "$archive" "$unpack"
    fi
}

update_host_zig_cache() {
    local src=$1
    local host_dir="$RUNNER_TEMP/host-zig"
    rm -rf "$host_dir"
    mkdir -p "$host_dir"
    cp -a "$src/zig" "$src/lib" "$host_dir/"
}

package_compiler() {
    local dist=$1
    cp LICENSE README.md "$RUNNER_TEMP/$dist/"
    test -f "$RUNNER_TEMP/$dist/lib/std/std.zig"
    echo "Packaging $dist with parallel xz..."
    tar -I 'xz -T0' -C "$RUNNER_TEMP" -cf "$GITHUB_WORKSPACE/$dist.tar.xz" "$dist"
}

source_version() {
    python3 -c '
import re, sys
s = open("build.zig").read()
m = re.search(
    r"const zig_version: std\.SemanticVersion = \.\{ \.major = (\d+), \.minor = (\d+), \.patch = (\d+) \};",
    s,
)
assert m, "zig_version not found in build.zig"
print(".".join(m.groups()) + "-dev.0+" + sys.argv[1][:9])
' "$SOURCE_REVISION"
}

build_target_direct() {
    local host_zig=$1 target=$2 cpu=$3 toolchain=$4 dist=$5 version=$6
    unset ZIG_LIB_DIR
    export ZIG_GLOBAL_CACHE_DIR="$RUNNER_TEMP/zig-global-cache"
    export ZIG_LOCAL_CACHE_DIR="$RUNNER_TEMP/zig-local-cache"
    rm -rf "$RUNNER_TEMP/$dist"
    "$host_zig" build --zig-lib="$PWD/lib" \
        --prefix "$RUNNER_TEMP/$dist" --search-prefix "$toolchain" \
        --maxrss 14000000000 \
        -Dtarget="$target" -Dcpu="$cpu" -Doptimize=fast \
        -Dstatic-llvm -Duse-zig-libcxx -Dflat -Dno-langref -Dno-build-docs -Dstrip \
        -Dversion-string="$version"
}

bootstrap_linux_cmake() {
    local version=$1 global_cache=$2
    local toolchain="$RUNNER_TEMP/zig+llvm+lld+clang-$linux_target-$toolchain_version"
    download_toolchain "$linux_target" "$linux_toolchain_sha256"
    unset ZIG_LIB_DIR
    export ZIG_GLOBAL_CACHE_DIR="$global_cache"
    export ZIG_LOCAL_CACHE_DIR="$RUNNER_TEMP/host-local-cache"
    rm -rf "$RUNNER_TEMP/bootstrap" "$RUNNER_TEMP/$linux_dist" "$global_cache" "$RUNNER_TEMP/host-local-cache"
    cmake -S . -B "$RUNNER_TEMP/bootstrap" -G Ninja \
        -DCMAKE_PREFIX_PATH="$toolchain" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$RUNNER_TEMP/$linux_dist" \
        -DCMAKE_C_COMPILER="$toolchain/bin/zig;cc;-target;$linux_target;-mcpu=$linux_cpu" \
        -DCMAKE_CXX_COMPILER="$toolchain/bin/zig;c++;-target;$linux_target;-mcpu=$linux_cpu" \
        -DZIG_TARGET_TRIPLE="$linux_target" -DZIG_TARGET_MCPU="$linux_cpu" \
        -DZIG_STATIC=ON -DZIG_NO_LIB=OFF -DZIG_VERSION="$version" \
        '-DZIG_EXTRA_BUILD_ARGS=-Dflat;-Dno-langref;-Dno-build-docs;--maxrss;14000000000'
    cmake --build "$RUNNER_TEMP/bootstrap" --target install --parallel "$(nproc)"
}

build_linux() {
    local toolchain="$RUNNER_TEMP/zig+llvm+lld+clang-$linux_target-$toolchain_version"
    local host_zig="$RUNNER_TEMP/host-zig/zig"
    cd compiler-source
    local version
    version=$(source_version)
    if [[ -x "$host_zig" ]] && build_target_direct "$host_zig" "$linux_target" "$linux_cpu" "$toolchain" "$linux_dist" "$version"; then
        echo "Built Linux compiler directly with host zig ($("$host_zig" version))."
    else
        if [[ -x "$host_zig" ]]; then
            echo "::warning::Direct Linux build with host zig failed; falling back to CMake bootstrap."
        else
            echo "No host zig available; building Linux compiler via CMake bootstrap."
        fi
        rm -rf "$RUNNER_TEMP/zig-local-cache"
        bootstrap_linux_cmake "$version" "$RUNNER_TEMP/zig-global-cache"
        update_host_zig_cache "$RUNNER_TEMP/$linux_dist"
    fi
    du -sh "$RUNNER_TEMP/zig-global-cache" "$RUNNER_TEMP/host-zig" || true
    emit_host_zig_key
    package_compiler "$linux_dist"
}

build_macos() {
    local toolchain="$RUNNER_TEMP/zig+llvm+lld+clang-$macos_target-$toolchain_version"
    local host_zig="$RUNNER_TEMP/host-zig/zig"
    cd compiler-source
    local version
    version=$(source_version)
    if [[ -x "$host_zig" ]] && build_target_direct "$host_zig" "$macos_target" "$macos_cpu" "$toolchain" "$macos_dist" "$version"; then
        echo "Cross-compiled macOS compiler directly with host zig ($("$host_zig" version))."
    else
        if [[ -x "$host_zig" ]]; then
            echo "::warning::Direct macOS cross-compile with host zig failed; bootstrapping matching host zig via CMake."
        else
            echo "No host zig available; bootstrapping matching host zig via CMake."
        fi
        rm -rf "$RUNNER_TEMP/zig-local-cache" "$RUNNER_TEMP/zig-global-cache"
        bootstrap_linux_cmake "$version" "$RUNNER_TEMP/host-global-cache"
        update_host_zig_cache "$RUNNER_TEMP/$linux_dist"
        rm -rf "$RUNNER_TEMP/bootstrap" "$RUNNER_TEMP/$linux_dist" "$RUNNER_TEMP/host-local-cache" "$RUNNER_TEMP/host-global-cache"
        build_target_direct "$host_zig" "$macos_target" "$macos_cpu" "$toolchain" "$macos_dist" "$version"
    fi
    du -sh "$RUNNER_TEMP/zig-global-cache" || true
    emit_host_zig_key
    package_compiler "$macos_dist"
}

verify_package() {
    local dist=$1 archive=$2
    mkdir -p "$RUNNER_TEMP/package-check"
    tar -xf "$archive" -C "$RUNNER_TEMP/package-check"
    local zig="$RUNNER_TEMP/package-check/$dist/zig"
    unset ZIG_LIB_DIR
    "$zig" version
    printf '%s\n' \
        'const std = @import("std");' \
        'pub fn main() void { std.safety.assert(std.mem.eql(u8, "zig", "zig")); }' \
        > "$RUNNER_TEMP/package-check/host.zig"
    "$zig" build-exe "$RUNNER_TEMP/package-check/host.zig" -fllvm \
        -femit-bin="$RUNNER_TEMP/package-check/host"
    "$RUNNER_TEMP/package-check/host"
    printf '%s\n' 'export fn kernel(out: *u32) callconv(.kernel) void { out.* = 42; }' \
        > "$RUNNER_TEMP/package-check/kernel.zig"
    "$zig" build-exe "$RUNNER_TEMP/package-check/kernel.zig" -target nvptx64-cuda \
        -mcpu=sm_80 -fno-llvm -femit-bin="$RUNNER_TEMP/package-check/kernel.ptx"
    grep -q '\.entry kernel' "$RUNNER_TEMP/package-check/kernel.ptx"
}

publish_release() {
    local linux="$linux_dist.tar.xz" macos="$macos_dist.tar.xz"
    test -s "packages/$linux"
    test -s "packages/$macos"
    (cd packages && sha256sum "$linux" "$macos" > SHA256SUMS)

    local tag="${RELEASE_TAG:-${GITHUB_REF_NAME:-}}"
    test -n "$tag"
    [[ "$SOURCE_REVISION" =~ ^[0-9a-f]{40}$ ]]

    gh release create "$tag" "packages/$linux" "packages/$macos" packages/SHA256SUMS \
        --verify-tag --prerelease --title "$tag" \
        --notes "Compiler source: https://forge.bc3.moe/bob/zig-nvptx/commit/$SOURCE_REVISION
Toolchain: LLVM/Clang/LLD from Zig $toolchain_version."
}

case "${1:-}" in
    source)
        if [[ -n "${INPUT_REVISION:-}" ]]; then
            revision=${INPUT_REVISION//[[:space:]]/}
        else
            revision=$(git ls-remote https://forge.bc3.moe/bob/zig-nvptx.git refs/heads/nvptx | cut -f1)
        fi
        [[ "$revision" =~ ^[0-9a-f]{40}$ ]]
        echo "revision=$revision" >> "$GITHUB_OUTPUT"
        ;;
    linux-download)
        checkout_compiler
        download_toolchain "$linux_target" "$linux_toolchain_sha256"
        ensure_host_zig
        emit_host_zig_key
        ;;
    linux-build) build_linux ;;
    linux-check) verify_package "$linux_dist" "$GITHUB_WORKSPACE/$linux_dist.tar.xz" ;;
    macos-download)
        checkout_compiler
        download_toolchain "$macos_target" "$macos_toolchain_sha256"
        ensure_host_zig
        emit_host_zig_key
        ;;
    macos-build) build_macos ;;
    macos-check) verify_package "$macos_dist" "$GITHUB_WORKSPACE/packages/$macos_dist.tar.xz" ;;
    publish) publish_release ;;
    *) echo "usage: $0 {source|linux-download|linux-build|linux-check|macos-download|macos-build|macos-check|publish}" >&2; exit 2 ;;
esac
