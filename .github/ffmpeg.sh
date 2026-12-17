#!/usr/bin/env bash
# ffmpeg.sh <target> [output]
set -euo pipefail

target="${1:?target is required}"
output="${2:-dist/ffmpeg}"

ffmpeg_version=9.1
ffmpeg_source=1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433
zlib_commit=99623ef7097352da7993ba614161fd6a311e046e
x264_commit=c24e06c2e184345ceb33eb20a15d1024d9fd3497
x265_commit=217c4f9b88a06513afb7ea44d55b832d6618f80c
svtav1_commit=5fdf6b2f373bd96256bb6b45f892077b1b4431d9
dav1d_commit=6c7bee685677fd997a431302be4fea8ea4017606
nvcodec_commit=f2053071ea93137255b6dcf42e9b4c9e0965a44e
amf_commit=57ee0cfb0e1a08d9041f77435653794c1b012be0
libvpl_commit=412c5cffe3022d5ebb8a955c3b30afe7bd2e3929
vk_headers_commit=88487f687f3100ebe1d3559a8a34d971ee85b977
vk_shim_commit=65b3936528cd92eb4ea3de485d03f858a3850484
libva_commit=f052e984e0c8bf10784198cc311b23c567b1367f
implib_commit=a3e167cf978a5b8a38ec0f710d8c4331e8dcdd9a

case "$target" in
  x86_64-unknown-linux-gnu | x86_64-pc-windows-msvc | aarch64-apple-darwin | x86_64-apple-darwin) ;;
  *)
    echo "unsupported ffmpeg target: $target" >&2
    exit 1
    ;;
esac

root="$(pwd -P)"
work="$root/target/ffmpeg-$target"
prefix="$work/prefix"
stage="$work/stage"
mkdir -p "$work" "$prefix/include" "$prefix/lib/pkgconfig" "$stage"
case "$output" in
  /*) ;;
  *) output="$root/$output" ;;
esac
jobs="$(getconf _NPROCESSORS_ONLN)"

export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git -c safe.directory="$root" show -s --format=%ct HEAD 2> /dev/null || echo 1700000000)}"
export TZ=UTC
export LC_ALL=C

fetch_git() {
  local dir="$1" repo="$2" commit="$3"
  [[ -d "$dir/.git" ]] && return 0
  mkdir -p "$dir"
  git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$repo" "$commit"
  git -C "$dir" checkout -q FETCH_HEAD
}

fetch_tar() {
  local url="$1" hash="$2" dest="$3"
  [[ -d "$dest" ]] && return 0
  curl --retry 5 --retry-all-errors --retry-delay 2 -fsSL "$url" -o "$work/download"
  local actual
  actual="$(sha256sum "$work/download" 2> /dev/null || shasum -a 256 "$work/download")"
  if [[ "${actual%% *}" != "$hash" ]]; then
    echo "$url does not have the pinned hash" >&2
    exit 1
  fi
  tar -xf "$work/download" -C "$work"
  rm "$work/download"
}

if [[ "$target" == *-apple-darwin ]]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-12.0}"
  arch=aarch64
  [[ "$target" == x86_64-* ]] && arch=x86_64
  x264_args=(--prefix="$prefix" --enable-static --enable-pic --disable-cli --disable-lavf --disable-swscale --bit-depth=all)
  ff_args=(
    --prefix="$stage"
    --install-name-dir=@rpath
    --pkg-config=pkg-config
    --pkg-config-flags=--static
    --enable-shared
    --disable-static
    --disable-debug
    --disable-programs
    --disable-doc
    --disable-avdevice
    --disable-avfilter
    --disable-autodetect
    --disable-encoders
    "--enable-encoder=libx264,h264_videotoolbox,hevc_videotoolbox,mjpeg,aac,aac_at"
    --enable-videotoolbox
    --enable-audiotoolbox
    --enable-zlib
    --enable-gpl
    --enable-libx264
  )
  if [[ "$(uname -s)" == Linux ]]; then
    : "${SDKROOT:?SDKROOT is required to cross-compile macOS FFmpeg on Linux}"
    cc="clang --target=$target --sysroot=$SDKROOT -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET"
    cxx="clang++ --target=$target --sysroot=$SDKROOT -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET"
    ldflags="-fuse-ld=lld --target=$target --sysroot=$SDKROOT -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET -Wl,-x"
    as="$cc"
    [[ "$target" == x86_64-* ]] && as=nasm
    # llvm-strip -x drops referenced local macho symbols in nasm objects
    x264_env=(CC="$cc" AS="$as" AR=llvm-ar RANLIB=llvm-ranlib STRIP='' LDFLAGS="$ldflags")
    x264_args+=(--host="$target")
    ff_args+=(
      --enable-cross-compile
      "--arch=$arch"
      --target-os=darwin
      --host-cc=clang
      "--cc=$cc"
      "--cxx=$cxx"
      --ar=llvm-ar
      --ranlib=llvm-ranlib
      --nm=llvm-nm
      --disable-stripping
      "--extra-ldflags=$ldflags"
    )
  else
    x264_env=()
    if [[ "$target" == x86_64-apple-darwin && "$(uname -m)" != x86_64 ]]; then
      x264_args+=(--host=x86_64-apple-darwin)
      ff_args+=(--enable-cross-compile --arch=x86_64 --target-os=darwin '--extra-cflags=-arch x86_64' '--extra-ldflags=-arch x86_64')
    fi
  fi

  fetch_git "$work/x264" https://github.com/mirror/x264.git "$x264_commit"
  if [[ ! -f "$prefix/lib/libx264.a" ]]; then
    (
      cd "$work/x264"
      env ${x264_env[@]+"${x264_env[@]}"} ./configure "${x264_args[@]}"
      make -j"$jobs" install
    )
  fi

  fetch_tar "https://ffmpeg.org/releases/ffmpeg-$ffmpeg_version.tar.xz" "$ffmpeg_source" "$work/ffmpeg-$ffmpeg_version"
  rm -rf "$stage" "$work/ffmpeg-build"
  mkdir -p "$work/ffmpeg-build"
  (
    cd "$work/ffmpeg-build"
    env -u PKG_CONFIG_PATH PKG_CONFIG_LIBDIR="$prefix/lib/pkgconfig" \
      "$work/ffmpeg-$ffmpeg_version/configure" "${ff_args[@]}" || {
      tail -n 60 ffbuild/config.log >&2
      exit 1
    }
    make -j"$jobs" install
  )

  rm -rf "$output"
  mkdir -p "$output/include" "$output/lib/pkgconfig"
  cp -r "$stage/include/." "$output/include/"
  cp -a "$stage/lib/pkgconfig/"*.pc "$output/lib/pkgconfig/"
  for pc in "$output/lib/pkgconfig/"*.pc; do
    # shellcheck disable=SC2016
    sed -e 's|^prefix=.*|prefix=${pcfiledir}/../..|' -e '/^Libs\.private:/d' "$pc" > "$pc.tmp"
    mv "$pc.tmp" "$pc"
  done
  cp -a "$stage/lib/"*.dylib "$output/lib/"
  {
    for item in \
      "FFmpeg:$work/ffmpeg-$ffmpeg_version/COPYING.GPLv2" \
      "x264:$work/x264/COPYING"; do
      name="${item%%:*}"
      file="${item#*:}"
      [[ -f "$file" ]] || continue
      printf '=== %s ===\n\n' "$name"
      cat "$file"
      printf '\n\n'
    done
  } > "$output/LICENSE.txt"
  exit 0
fi

if [[ "$target" == x86_64-pc-windows-msvc ]]; then
  cross=x86_64-w64-mingw32
  cc="$cross-gcc"
  cxx="$cross-g++"
  ar="$cross-ar"
  ranlib="$cross-ranlib"
  nm="$cross-nm"
  strip_tool="$cross-strip"
  dlltool="$cross-dlltool"
  common_cflags="-O2 -I$prefix/include"
  common_ldflags="-L$prefix/lib -static-libgcc -static-libstdc++"
  # force static winpthread over mingw's libpthread.dll.a so dlls stay standalone
  winpthread="$("$cc" -print-file-name=libwinpthread.a)"
  if [[ -f "$winpthread" ]]; then
    ln -sf "$winpthread" "$prefix/lib/libwinpthread.a"
    ln -sf "$winpthread" "$prefix/lib/libpthread.a"
  fi

  cat > "$work/toolchain.cmake" << EOF
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_C_COMPILER $cc)
set(CMAKE_CXX_COMPILER $cxx)
set(CMAKE_RC_COMPILER $cross-windres)
set(CMAKE_AR $(command -v "$ar"))
set(CMAKE_RANLIB $(command -v "$ranlib"))
set(CMAKE_FIND_ROOT_PATH $prefix)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
EOF

  cat > "$work/cross.meson" << EOF
[binaries]
c = '$cc'
cpp = '$cxx'
ar = '$ar'
strip = '$strip_tool'
pkgconfig = 'pkg-config'
nasm = 'nasm'

[built-in options]
c_args = ['-O2', '-I$prefix/include']
cpp_args = ['-O2', '-I$prefix/include']
c_link_args = ['-L$prefix/lib', '-static-libgcc', '-static-libstdc++']
cpp_link_args = ['-L$prefix/lib', '-static-libgcc', '-static-libstdc++']

[host_machine]
system = 'windows'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'
EOF

  cmake_common=(
    -G Ninja
    "-DCMAKE_TOOLCHAIN_FILE=$work/toolchain.cmake"
    -DCMAKE_BUILD_TYPE=Release
    "-DCMAKE_INSTALL_PREFIX=$prefix"
    -DCMAKE_INSTALL_LIBDIR=lib
  )
  meson_cross=(--cross-file="$work/cross.meson")
else
  cross=''
  cc=gcc
  cxx=g++
  ar=gcc-ar
  ranlib=gcc-ranlib
  nm=gcc-nm
  common_cflags="-O2 -fPIC -I$prefix/include"
  common_ldflags="-L$prefix/lib"
  cmake_common=(
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    "-DCMAKE_INSTALL_PREFIX=$prefix"
    -DCMAKE_INSTALL_LIBDIR=lib
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    "-DCMAKE_C_COMPILER=$cc"
    "-DCMAKE_CXX_COMPILER=$cxx"
  )
  meson_cross=()
fi

export CC="$cc" CXX="$cxx" AR="$ar" RANLIB="$ranlib" NM="$nm"
export CFLAGS="$common_cflags" CXXFLAGS="$common_cflags" LDFLAGS="$common_ldflags"
export PKG_CONFIG_LIBDIR="$prefix/lib/pkgconfig:$prefix/share/pkgconfig"
unset PKG_CONFIG_PATH

fetch_git "$work/zlib" https://github.com/madler/zlib.git "$zlib_commit"
if [[ ! -f "$prefix/lib/libz.a" ]]; then
  if [[ "$target" == x86_64-pc-windows-msvc ]]; then
    (
      cd "$work/zlib"
      CHOST="$cross" ./configure --prefix="$prefix" --static
      make -j"$jobs" install
    )
  else
    (
      cd "$work/zlib"
      ./configure --prefix="$prefix" --static
      make -j"$jobs" install
    )
  fi
fi

fetch_git "$work/x264" https://github.com/mirror/x264.git "$x264_commit"
if [[ ! -f "$prefix/lib/libx264.a" ]]; then
  x264_args=(--prefix="$prefix" --enable-static --enable-pic --disable-cli --disable-lavf --disable-swscale --bit-depth=all)
  if [[ "$target" == x86_64-pc-windows-msvc ]]; then
    x264_args+=(--host="$cross" --cross-prefix="$cross-")
  fi
  (
    cd "$work/x264"
    ./configure "${x264_args[@]}"
    make -j"$jobs" install
  )
fi

fetch_git "$work/x265" https://github.com/Multicorewareinc/x265.git "$x265_commit"
if [[ ! -f "$prefix/lib/libx265.a" ]]; then
  if ! grep -q '^#include <cstdint>' "$work/x265/source/dynamicHDR10/json11/json11.cpp"; then
    sed -i '1i#include <cstdint>' "$work/x265/source/dynamicHDR10/json11/json11.cpp"
  fi
  x265_cfg=(
    "${cmake_common[@]}"
    -DCMAKE_DISABLE_FIND_PACKAGE_Git=ON
    -DENABLE_SHARED=OFF
    -DENABLE_CLI=OFF
    -DCMAKE_ASM_NASM_FLAGS=-w-macro-params-legacy
    -DENABLE_ALPHA=ON
  )
  cmake "${x265_cfg[@]}" -DHIGH_BIT_DEPTH=ON -DEXPORT_C_API=OFF -DENABLE_HDR10_PLUS=ON -DMAIN12=ON \
    -S "$work/x265/source" -B "$work/x265/build12"
  cmake "${x265_cfg[@]}" -DHIGH_BIT_DEPTH=ON -DEXPORT_C_API=OFF -DENABLE_HDR10_PLUS=ON \
    -S "$work/x265/source" -B "$work/x265/build10"
  cmake "${x265_cfg[@]}" -DEXTRA_LIB="x265_main10.a;x265_main12.a" -DEXTRA_LINK_FLAGS=-L. \
    -DLINKED_10BIT=ON -DLINKED_12BIT=ON \
    -S "$work/x265/source" -B "$work/x265/build8"
  cmake --build "$work/x265/build12" -j"$jobs"
  cmake --build "$work/x265/build10" -j"$jobs"
  cp "$work/x265/build12/libx265.a" "$work/x265/build8/libx265_main12.a"
  cp "$work/x265/build10/libx265.a" "$work/x265/build8/libx265_main10.a"
  cmake --build "$work/x265/build8" -j"$jobs"
  (
    cd "$work/x265/build8"
    mv libx265.a libx265_main.a
    "${cross:+$cross-}ar" -M << 'EOF'
CREATE libx265.a
ADDLIB libx265_main.a
ADDLIB libx265_main10.a
ADDLIB libx265_main12.a
SAVE
END
EOF
  )
  cmake --install "$work/x265/build8"
  echo "Libs.private: -lstdc++" >> "$prefix/lib/pkgconfig/x265.pc"
fi

fetch_git "$work/svtav1" https://github.com/AOMediaCodec/SVT-AV1.git "$svtav1_commit"
if [[ ! -f "$prefix/lib/libSvtAv1Enc.a" ]]; then
  cmake "${cmake_common[@]}" \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DBUILD_APPS=OFF -DSVT_AV1_LTO=OFF \
    -S "$work/svtav1" -B "$work/svtav1/build"
  cmake --build "$work/svtav1/build" -j"$jobs"
  cmake --install "$work/svtav1/build"
fi

fetch_git "$work/dav1d" https://github.com/videolan/dav1d.git "$dav1d_commit"
if [[ ! -f "$prefix/lib/libdav1d.a" ]]; then
  meson setup "$work/dav1d/build" "$work/dav1d" \
    --prefix="$prefix" --libdir=lib --buildtype=release --default-library=static \
    -Denable_tools=false -Denable_tests=false -Denable_examples=false "${meson_cross[@]}"
  ninja -C "$work/dav1d/build" -j"$jobs" install
fi

fetch_git "$work/nvcodec" https://github.com/FFmpeg/nv-codec-headers.git "$nvcodec_commit"
if [[ ! -f "$prefix/lib/pkgconfig/ffnvcodec.pc" ]]; then
  make -C "$work/nvcodec" PREFIX="$prefix" install
fi

fetch_git "$work/amf" https://github.com/GPUOpen-LibrariesAndSDKs/AMF.git "$amf_commit"
if [[ ! -d "$prefix/include/AMF" ]]; then
  cp -r "$work/amf/amf/public/include" "$prefix/include/AMF"
fi

fetch_git "$work/libvpl" https://github.com/intel/libvpl.git "$libvpl_commit"
if [[ ! -f "$prefix/lib/libvpl.a" ]]; then
  sed -i 's/^#if _MSC_VER < 1400$/#if defined(_MSC_VER) \&\& _MSC_VER < 1400/' \
    "$work/libvpl/libvpl/src/windows/mfx_dispatcher_defs.h"
  cmake "${cmake_common[@]}" \
    -DCMAKE_INSTALL_BINDIR="$prefix/bin" -DCMAKE_INSTALL_LIBDIR="$prefix/lib" \
    -DBUILD_DISPATCHER=ON -DBUILD_DEV=ON -DBUILD_PREVIEW=OFF -DBUILD_TOOLS=OFF \
    -DBUILD_TOOLS_ONEVPL_EXPERIMENTAL=OFF -DINSTALL_EXAMPLE_CODE=OFF \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF \
    -S "$work/libvpl" -B "$work/libvpl/build"
  cmake --build "$work/libvpl/build" -j"$jobs"
  cmake --install "$work/libvpl/build"
  echo "Libs.private: -lstdc++" >> "$prefix/lib/pkgconfig/vpl.pc"
fi

fetch_git "$work/vk-shim" https://github.com/BtbN/Vulkan-Shim-Loader.git "$vk_shim_commit"
fetch_git "$work/vk-shim/Vulkan-Headers" https://github.com/KhronosGroup/Vulkan-Headers.git "$vk_headers_commit"
if [[ ! -f "$prefix/lib/pkgconfig/vulkan.pc" ]]; then
  cmake "${cmake_common[@]}" \
    -DVULKAN_HEADERS_ENABLE_MODULE=NO -DVULKAN_HEADERS_ENABLE_TESTS=NO -DVULKAN_HEADERS_ENABLE_INSTALL=YES \
    -S "$work/vk-shim/Vulkan-Headers" -B "$work/vk-shim/Vulkan-Headers/build"
  cmake --install "$work/vk-shim/Vulkan-Headers/build"
  cmake "${cmake_common[@]}" -DVULKAN_SHIM_IMPERSONATE=ON \
    -S "$work/vk-shim" -B "$work/vk-shim/build"
  cmake --build "$work/vk-shim/build" -j"$jobs"
  cmake --install "$work/vk-shim/build"
fi

# lazy dlopen stubs avoid hard libva and libdrm runtime dependencies
if [[ "$target" == x86_64-unknown-linux-gnu ]]; then
  fetch_git "$work/implib" https://github.com/yugr/Implib.so.git "$implib_commit"
  fetch_git "$work/libva" https://github.com/intel/libva.git "$libva_commit"

  gen_implib() {
    local in_so="$1" out_a="$2"
    local tmp
    tmp="$(mktemp -d)"
    (
      cd "$tmp"
      python3 "$work/implib/implib-gen.py" --target x86_64-linux-gnu --dlopen --lazy-load "$in_so"
      gcc -O2 -fPIC -Wa,--noexecstack -DIMPLIB_HIDDEN_SHIMS -c ./*.tramp.S ./*.init.c
      ar -rcs "$out_a" ./*.tramp.o ./*.init.o
    )
    rm -rf "$tmp"
  }

  if [[ ! -f "$prefix/lib/libdrm.a" ]]; then
    drm_so="$(find /usr/lib /usr/lib64 -name 'libdrm.so.2' 2> /dev/null | head -1)"
    test -n "$drm_so"
    gen_implib "$drm_so" "$prefix/lib/libdrm.a"
    drm_pc="$(PKG_CONFIG_LIBDIR=/usr/lib/x86_64-linux-gnu/pkgconfig:/usr/lib64/pkgconfig pkg-config --path libdrm)"
    drm_ver="$(PKG_CONFIG_LIBDIR=/usr/lib/x86_64-linux-gnu/pkgconfig:/usr/lib64/pkgconfig pkg-config --modversion libdrm)"
    drm_cflags="$(PKG_CONFIG_LIBDIR=/usr/lib/x86_64-linux-gnu/pkgconfig:/usr/lib64/pkgconfig pkg-config --cflags libdrm)"
    cat > "$prefix/lib/pkgconfig/libdrm.pc" << EOF
prefix=$prefix
libdir=\${prefix}/lib
Name: libdrm
Description: Userspace interface to kernel DRM services
Version: $drm_ver
Libs: -L\${libdir} -ldrm -ldl
Cflags: $drm_cflags
EOF
    test -n "$drm_pc"
  fi

  if [[ ! -f "$prefix/lib/libva.a" ]]; then
    PKG_CONFIG_LIBDIR=/usr/lib/x86_64-linux-gnu/pkgconfig:/usr/lib64/pkgconfig \
      meson setup "$work/libva/build" "$work/libva" \
      --prefix="$prefix" --libdir=lib --buildtype=release --default-library=shared \
      -Denable_docs=false -Ddisable_drm=false -Dwith_x11=no -Dwith_glx=no -Dwith_wayland=no
    ninja -C "$work/libva/build" -j"$jobs" install
    gen_implib "$prefix/lib/libva.so.2" "$prefix/lib/libva.a"
    gen_implib "$prefix/lib/libva-drm.so.2" "$prefix/lib/libva-drm.a"
    rm -f "$prefix"/lib/libva*.so*
    echo "Libs: -ldl" >> "$prefix/lib/pkgconfig/libva.pc"
    echo "Libs: -ldl" >> "$prefix/lib/pkgconfig/libva-drm.pc"
  fi
fi

fetch_tar "https://ffmpeg.org/releases/ffmpeg-$ffmpeg_version.tar.xz" "$ffmpeg_source" "$work/ffmpeg-$ffmpeg_version"
encoders="libx264,libx265,libsvtav1,h264_nvenc,hevc_nvenc,av1_nvenc,h264_amf,hevc_amf,av1_amf,h264_qsv,hevc_qsv,av1_qsv,h264_vulkan,hevc_vulkan,mjpeg,aac"
if [[ "$target" == x86_64-unknown-linux-gnu ]]; then
  encoders+=",h264_vaapi,hevc_vaapi,av1_vaapi"
fi

ff_args=(
  --prefix="$stage"
  --pkg-config=pkg-config
  --pkg-config-flags=--static
  --enable-shared
  --disable-static
  --disable-debug
  --disable-programs
  --disable-doc
  --disable-avdevice
  --disable-avfilter
  --disable-autodetect
  --disable-encoders
  "--enable-encoder=$encoders"
  --enable-gpl
  --enable-zlib
  --enable-libx264
  --enable-libx265
  --enable-libsvtav1
  --enable-libdav1d
  --enable-ffnvcodec
  --enable-nvenc
  --enable-nvdec
  --enable-cuvid
  --enable-amf
  --enable-libvpl
  --enable-vulkan
)

if [[ "$target" == x86_64-pc-windows-msvc ]]; then
  ff_args+=(
    --arch=x86_64
    --target-os=mingw32
    --cross-prefix="$cross-"
    --enable-d3d11va
    --enable-dxva2
    "--extra-cflags=$common_cflags"
    "--extra-cxxflags=$common_cflags"
    "--extra-ldflags=$common_ldflags -Wl,--exclude-libs,ALL -Wl,-s"
    "--extra-libs=-Wl,-Bstatic -lwinpthread -Wl,-Bdynamic -lole32 -luuid"
  )
else
  ff_args+=(
    --arch=x86_64
    --target-os=linux
    --cc="$cc"
    --cxx="$cxx"
    --ar="$ar"
    --ranlib="$ranlib"
    --nm="$nm"
    --enable-vaapi
    --enable-libdrm
    "--extra-cflags=$common_cflags"
    "--extra-cxxflags=$common_cflags"
    "--extra-ldflags=$common_ldflags -static-libstdc++ -Wl,--as-needed -Wl,-Bsymbolic -Wl,--exclude-libs,ALL -Wl,-s"
    "--extra-libs=-ldl -lm -lpthread"
  )
fi

rm -rf "$stage" "$work/ffmpeg-build"
mkdir -p "$work/ffmpeg-build"
(
  cd "$work/ffmpeg-build"
  "$work/ffmpeg-$ffmpeg_version/configure" "${ff_args[@]}" || {
    tail -n 60 ffbuild/config.log >&2
    exit 1
  }
  make -j"$jobs" install
)

rm -rf "$output"
mkdir -p "$output/include" "$output/lib/pkgconfig"
cp -r "$stage/include/." "$output/include/"
cp -a "$stage/lib/pkgconfig/"*.pc "$output/lib/pkgconfig/"
# shellcheck disable=SC2016
sed -i \
  -e 's|^prefix=.*|prefix=${pcfiledir}/../..|' \
  -e '/^Libs\.private:/d' \
  "$output/lib/pkgconfig/"*.pc

if [[ "$target" == x86_64-pc-windows-msvc ]]; then
  mkdir -p "$output/bin"
  cp "$stage/bin/"*.dll "$output/bin/"
  cp "$stage/lib/"*.{def,dll.a} "$output/lib/"
  lib_gen=''
  for tool in llvm-dlltool llvm-dlltool-22 llvm-dlltool-21 llvm-dlltool-20 llvm-dlltool-19 llvm-dlltool-18 llvm-dlltool-17 llvm-dlltool-16; do
    if command -v "$tool" > /dev/null 2>&1; then
      lib_gen="$tool"
      break
    fi
  done
  for def in "$stage/lib/"*.def; do
    base="$(basename "$def" .def)"
    libname="${base%-*}"
    if [[ -n "$lib_gen" ]]; then
      "$lib_gen" -m i386:x86-64 -d "$def" -l "$output/lib/$libname.lib" -D "$base.dll"
    else
      "$dlltool" -d "$def" -l "$output/lib/$libname.lib" -D "$base.dll"
    fi
  done
else
  cp -a "$stage/lib/"*.so* "$output/lib/"
fi

{
  for item in \
    "FFmpeg:$work/ffmpeg-$ffmpeg_version/COPYING.GPLv2" \
    "zlib:$work/zlib/LICENSE" \
    "x264:$work/x264/COPYING" \
    "x265:$work/x265/COPYING" \
    "SVT-AV1:$work/svtav1/LICENSE.md" \
    "dav1d:$work/dav1d/COPYING" \
    "nv-codec-headers:$work/nvcodec/README" \
    "AMF:$work/amf/LICENSE.txt" \
    "libvpl:$work/libvpl/LICENSE" \
    "Vulkan-Headers:$work/vk-shim/Vulkan-Headers/LICENSE.md" \
    "Vulkan-Shim-Loader:$work/vk-shim/LICENSE"; do
    name="${item%%:*}"
    file="${item#*:}"
    [[ -f "$file" ]] || continue
    printf '=== %s ===\n\n' "$name"
    cat "$file"
    printf '\n\n'
  done
  if [[ "$target" == x86_64-unknown-linux-gnu ]]; then
    for item in \
      "libva:$work/libva/COPYING" \
      "Implib.so:$work/implib/LICENSE"; do
      name="${item%%:*}"
      file="${item#*:}"
      [[ -f "$file" ]] || continue
      printf '=== %s ===\n\n' "$name"
      cat "$file"
      printf '\n\n'
    done
  fi
} > "$output/LICENSE.txt"
