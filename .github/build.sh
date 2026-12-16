#!/usr/bin/env bash
# build.sh <target> [output]
set -euo pipefail

target="${1:?target is required}"
output="${2:-dist}"
ffmpeg_version=9.1
ffmpeg_source=1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433
ffmpeg_release=autobuild-2026-11-30-12-45
ffmpeg_build=ffmpeg-n$ffmpeg_version-7-gb19b76de55
x264_commit=c24e06c2e184345ceb33eb20a15d1024d9fd3497
moltenvk_version=v1.4.2
moltenvk_package=f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e

cmake_args=()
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
    folder="$ffmpeg_build-linux64-gpl-shared-$ffmpeg_version"
    archive="$folder.tar.xz"
    hash=85073619134aceab23f39b27e60fc7fed27a59e15b40ad12555b172bf4b595a5
    ;;
  x86_64-pc-windows-msvc)
    prefix='' suffix=.dll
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
    folder="$ffmpeg_build-win64-gpl-shared-$ffmpeg_version"
    archive="$folder.zip"
    hash=65b78c3dd8e2885e1ac98f8ff39ae04fde4d88e9373fe30f24b87a4644ff3df4
    ;;
  aarch64-apple-darwin | x86_64-apple-darwin)
    prefix=lib suffix=.dylib
    export MACOSX_DEPLOYMENT_TARGET=12.0
    cmake_args+=('-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-x')
    if [[ "$target" == x86_64-apple-darwin ]]; then
      cmake_args+=(-DCMAKE_OSX_ARCHITECTURES=x86_64)
    fi
    ;;
  *)
    echo 'unsupported target' >&2
    exit 1
    ;;
esac

root="$(pwd -P)"
command -v cygpath > /dev/null 2>&1 && root="$(cygpath -m "$root")"
work="$root/target"
output="$root/$output"
mkdir -p "$work" "$output/bin/rife" "$output/licenses"
sha() { sha256sum "$@" 2> /dev/null || shasum -a 256 "$@"; }
# gets an archive, checks it against its pinned hash and unpacks it into the work folder
unpack() {
  curl -fsSL "$1" -o "$work/download"
  if [[ "$(sha "$work/download" | cut -d' ' -f1)" != "$2" ]]; then
    echo "$1 does not have the pinned hash" >&2
    exit 1
  fi
  (cd "$work" && cmake -E tar xf download)
  rm "$work/download"
}
SOURCE_DATE_EPOCH="$(git -c safe.directory="$root" show -s --format=%ct HEAD)"
export SOURCE_DATE_EPOCH
export TZ=UTC
export LC_ALL=C

cmake -S rife -B "$work/rife" -G Ninja -U FETCHCONTENT_FULLY_DISCONNECTED "${cmake_args[@]}"
cmake --build "$work/rife"
cp -r "$work/rife/models/rife-v4.6" "$output/bin/rife/"
cp "$work/rife/${prefix}interpolini_rife$suffix" "$output/bin/"
cp "$work/rife/source/LICENSE" "$output/licenses/rife-ncnn-vulkan.txt"
cp "$work/rife/_deps/ncnn-src/LICENSE.txt" "$output/licenses/ncnn.txt"
if [[ "$target" != *-apple-darwin ]]; then
  # macos has no tensorrt
  cp "$work/rife/${prefix}interpolini_rife_trt$suffix" "$output/bin/"
  cp "$work/rife/_deps/tensorrt-src/LICENSE" "$output/licenses/tensorrt-headers.txt"

  unpack "https://github.com/BtbN/FFmpeg-Builds/releases/download/$ffmpeg_release/$archive" "$hash"
  mv "$work/$folder" "$output/ffmpeg"
else
  # apple killed vulkan so we bring our own
  unpack "https://github.com/KhronosGroup/MoltenVK/releases/download/$moltenvk_version/MoltenVK-macos.tar" "$moltenvk_package"
  cp "$work/MoltenVK/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib" "$output/bin/"
  cp "$work/MoltenVK/LICENSE" "$output/licenses/moltenvk.txt"
fi

if [[ "$target" == *-apple-darwin && "${FFMPEG_CACHE_HIT:-}" != true ]]; then
  jobs="$(getconf _NPROCESSORS_ONLN)"
  x264_args=()
  ffmpeg_args=()
  if [[ "$target" == x86_64-apple-darwin && "$(uname -m)" != x86_64 ]]; then
    x264_args+=(--host=x86_64-apple-darwin)
    ffmpeg_args+=(--enable-cross-compile --arch=x86_64 --target-os=darwin '--extra-cflags=-arch x86_64' '--extra-ldflags=-arch x86_64')
  fi
  git init -q "$work/x264"
  git -C "$work/x264" fetch -q --depth 1 https://github.com/mirror/x264.git "$x264_commit"
  git -C "$work/x264" checkout -q FETCH_HEAD
  (
    cd "$work/x264"
    ./configure --prefix="$work/x264-built" --enable-static --enable-pic --disable-cli "${x264_args[@]}"
    make -j"$jobs" install
  )
  unpack "https://ffmpeg.org/releases/ffmpeg-$ffmpeg_version.tar.xz" "$ffmpeg_source"
  (
    cd "$work/ffmpeg-$ffmpeg_version"
    PKG_CONFIG_PATH="$work/x264-built/lib/pkgconfig" ./configure --prefix="$output/ffmpeg" --install-name-dir=@rpath \
      --enable-shared --disable-static --disable-programs --disable-doc --disable-avdevice --disable-avfilter \
      --disable-autodetect --enable-videotoolbox --enable-audiotoolbox --enable-zlib --enable-gpl --enable-libx264 \
      "${ffmpeg_args[@]}"
    make -j"$jobs" install
    cp COPYING.GPLv2 "$output/ffmpeg/LICENSE.txt"
  )
fi
{
  echo "Commit: $(git -c safe.directory="$root" rev-parse HEAD)"
  echo "Target: $target"
  echo "FFmpeg: $ffmpeg_version"
} > "$output/BUILD.txt"
