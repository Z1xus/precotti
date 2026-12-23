#!/usr/bin/env bash
# build.sh <target> [output]
set -euo pipefail

target="${1:?target is required}"
output="${2:-dist}"
ffmpeg_version=9.1
moltenvk_version=v1.4.2
moltenvk_package=f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e
sdk_version=26.1
sdk_package=beee7212d265a6d2867d0236cc069314b38d5fb3486a6515734e76fa210c784c
xwin_version=0.10.0
xwin_package=d870eb4b2f390878af6da1ccd3cf321d22fcb72720984853b4be732ae597fc88

root="$(pwd -P)"
command -v cygpath > /dev/null 2>&1 && root="$(cygpath -m "$root")"
work="$root/target"
case "$output" in
  /* | [A-Za-z]:/*) ;;
  *) output="$root/$output" ;;
esac
mkdir -p "$work" "$output/bin/rife" "$output/licenses"
sha() { sha256sum "$@" 2> /dev/null || shasum -a 256 "$@"; }
# gets an archive, checks it against its pinned hash and unpacks it into the work folder
unpack() {
  curl --retry 5 --retry-all-errors --retry-delay 2 -fsSL "$1" -o "$work/download"
  if [[ "$(sha "$work/download" | cut -d' ' -f1)" != "$2" ]]; then
    echo "$1 does not have the pinned hash" >&2
    exit 1
  fi
  (cd "$work" && cmake -E tar xf download)
  rm "$work/download"
}

cmake_args=()
if command -v ccache > /dev/null 2>&1; then
  cmake_args+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

case "$target" in
  x86_64-unknown-linux-gnu)
    prefix=lib suffix=.so
    if [[ -x /usr/bin/make ]]; then export MAKE="${MAKE:-/usr/bin/make}"; fi
    for ver in '' -22 -21 -20 -19 -18 -17 -16; do
      if command -v "clang$ver" > /dev/null 2>&1 && command -v "clang++$ver" > /dev/null 2>&1 \
        && command -v "ld.lld$ver" > /dev/null 2>&1 && command -v "llvm-ar$ver" > /dev/null 2>&1; then
        cmake_args+=(
          "-DCMAKE_C_COMPILER=clang$ver"
          "-DCMAKE_CXX_COMPILER=clang++$ver"
          "-DCMAKE_AR=$(command -v "llvm-ar$ver")"
          "-DCMAKE_RANLIB=$(command -v "llvm-ranlib$ver")"
          "-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld$ver -Wl,-s"
        )
        break
      fi
    done
    ;;
  x86_64-pc-windows-msvc)
    prefix='' suffix=.dll
    if [[ "$(uname -s)" == Linux ]]; then
      xwin_dir="${XWIN_DIR:-$work/xwin-$xwin_version}"
      if [[ ! -d "$xwin_dir/crt" || ! -d "$xwin_dir/sdk" ]]; then
        xwin_bin="$work/xwin-$xwin_version-x86_64-unknown-linux-musl/xwin"
        [[ -x "$xwin_bin" ]] || unpack "https://github.com/Jake-Shadle/xwin/releases/download/$xwin_version/xwin-$xwin_version-x86_64-unknown-linux-musl.tar.gz" "$xwin_package"
        "$xwin_bin" --accept-license --arch x86_64 --cache-dir "$work/xwin-dl" splat --output "$xwin_dir"
        rm -rf "$work/xwin-dl" "$work/xwin-$xwin_version-x86_64-unknown-linux-musl"
      fi
      if ! command -v clang-cl > /dev/null 2>&1; then
        mkdir -p "$work/bin"
        ln -sf "$(command -v clang)" "$work/bin/clang-cl"
        export PATH="$work/bin:$PATH"
      fi
      cat > "$work/toolchain-$target.cmake" << EOF
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)
set(CMAKE_C_COMPILER $(command -v clang-cl))
set(CMAKE_CXX_COMPILER $(command -v clang-cl))
set(CMAKE_LINKER $(command -v lld-link))
set(CMAKE_AR $(command -v llvm-lib))
set(CMAKE_C_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_CXX_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_MT "")
set(_xwin_inc "-imsvc$xwin_dir/crt/include -imsvc$xwin_dir/sdk/include/ucrt -imsvc$xwin_dir/sdk/include/um -imsvc$xwin_dir/sdk/include/shared")
set(CMAKE_C_FLAGS_INIT "\${_xwin_inc} -Wno-msvc-not-found")
set(CMAKE_CXX_FLAGS_INIT "\${_xwin_inc} -Wno-msvc-not-found")
set(_xwin_lib "/libpath:$xwin_dir/crt/lib/x86_64 /libpath:$xwin_dir/sdk/lib/ucrt/x86_64 /libpath:$xwin_dir/sdk/lib/um/x86_64")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "\${_xwin_lib}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "\${_xwin_lib}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "\${_xwin_lib}")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
EOF
      cmake_args+=("-DCMAKE_TOOLCHAIN_FILE=$work/toolchain-$target.cmake")
    else
      llvm_bin="/c/Program Files/LLVM/bin"
      if [[ -d "$llvm_bin" ]]; then export PATH="$llvm_bin:$PATH"; fi
      if [[ -n "${VCToolsInstallDir:-}" ]]; then
        vs_llvm="$(cygpath -u "$VCToolsInstallDir")/../../Llvm/x64/bin"
        if [[ -d "$vs_llvm" ]]; then export PATH="$vs_llvm:$PATH"; fi
      fi
      if command -v clang-cl > /dev/null 2>&1 && command -v lld-link > /dev/null 2>&1 && command -v llvm-lib > /dev/null 2>&1; then
        cmake_args+=(
          -DCMAKE_C_COMPILER=clang-cl
          -DCMAKE_CXX_COMPILER=clang-cl
          -DCMAKE_LINKER=lld-link
          -DCMAKE_AR=llvm-lib
        )
      fi
    fi
    ;;
  aarch64-apple-darwin | x86_64-apple-darwin)
    prefix=lib suffix=.dylib
    export MACOSX_DEPLOYMENT_TARGET=12.0
    if [[ "$(uname -s)" == Linux ]]; then
      export SDKROOT="${SDKROOT:-$work/MacOSX$sdk_version.sdk}"
      [[ -d "$SDKROOT" ]] || unpack "https://github.com/joseluisq/macosx-sdks/releases/download/$sdk_version/MacOSX$sdk_version.sdk.tar.xz" "$sdk_package"
      arch=arm64
      [[ "$target" == x86_64-* ]] && arch=x86_64
      cat > "$work/toolchain-$target.cmake" << EOF
set(CMAKE_SYSTEM_NAME Darwin)
set(CMAKE_SYSTEM_PROCESSOR $arch)
set(CMAKE_OSX_ARCHITECTURES $arch)
set(CMAKE_OSX_DEPLOYMENT_TARGET $MACOSX_DEPLOYMENT_TARGET)
set(CMAKE_OSX_SYSROOT "$SDKROOT")
set(CMAKE_C_COMPILER $(command -v clang))
set(CMAKE_CXX_COMPILER $(command -v clang++))
set(CMAKE_C_COMPILER_TARGET $target)
set(CMAKE_CXX_COMPILER_TARGET $target)
set(CMAKE_AR $(command -v llvm-ar))
set(CMAKE_RANLIB $(command -v llvm-ranlib))
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld -Wl,-x")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=lld")
EOF
      cmake_args+=("-DCMAKE_TOOLCHAIN_FILE=$work/toolchain-$target.cmake")
    else
      cmake_args+=('-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-x')
      if [[ "$target" == x86_64-apple-darwin ]]; then
        cmake_args+=(-DCMAKE_OSX_ARCHITECTURES=x86_64)
      fi
    fi
    ;;
  *)
    echo 'unsupported target' >&2
    exit 1
    ;;
esac

SOURCE_DATE_EPOCH="$(git -c safe.directory="$root" show -s --format=%ct HEAD)"
export SOURCE_DATE_EPOCH
export TZ=UTC
export LC_ALL=C

rife_dir="$work/rife-$target"
cmake -S rife -B "$rife_dir" -G Ninja -U FETCHCONTENT_FULLY_DISCONNECTED ${cmake_args[@]+"${cmake_args[@]}"}
cmake --build "$rife_dir"
cp -r "$rife_dir/models/rife-v4.26" "$output/bin/rife/"
cp "$rife_dir/${prefix}interpolini_rife$suffix" "$output/bin/"
cp "$rife_dir/source/LICENSE" "$output/licenses/rife-ncnn-vulkan.txt"
cp "$rife_dir/_deps/ncnn-src/LICENSE.txt" "$output/licenses/ncnn.txt"
if [[ "$target" != *-apple-darwin ]]; then
  # macos has no tensorrt
  cp "$rife_dir/${prefix}interpolini_rife_trt$suffix" "$output/bin/"
  cp "$rife_dir/_deps/tensorrt-src/LICENSE" "$output/licenses/tensorrt-headers.txt"
else
  # apple killed vulkan so we bring our own
  [[ -d "$work/MoltenVK" ]] || unpack "https://github.com/KhronosGroup/MoltenVK/releases/download/$moltenvk_version/MoltenVK-macos.tar" "$moltenvk_package"
  cp "$work/MoltenVK/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib" "$output/bin/"
  cp "$work/MoltenVK/LICENSE" "$output/licenses/moltenvk.txt"
fi

if [[ "${FFMPEG_CACHE_HIT:-}" != true ]] && [[ "$(uname -s)" == Linux || "$target" == *-apple-darwin ]]; then
  bash "$root/.github/ffmpeg.sh" "$target" "$output/ffmpeg"
fi

{
  echo "Commit: $(git -c safe.directory="$root" rev-parse HEAD)"
  echo "Target: $target"
  echo "FFmpeg: $ffmpeg_version"
} > "$output/BUILD.txt"
