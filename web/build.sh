#!/bin/bash
# WebAssembly builds of tinyasr for the demo page: wasm32 + SIMD128 -> web/tinyasr.wasm (one thread), and with threads
# (atomics, shared memory imported from the page: std rebuilt with them, nightly Rust with rust-src) -> web/tinyasr-mt.wasm
set -eo pipefail
# Keep the checkout and toolchain paths out of the published binaries.
export CARGO_PROFILE_RELEASE_TRIM_PATHS=all
if [[ -n "$TINYLID_DIR" ]]; then TINYLID_DIR=$(cd "$TINYLID_DIR" && pwd); fi
cd "$(dirname "$0")/wasm"
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown || exit 1
cp target/wasm32-unknown-unknown/release/tinyasr_web.wasm ../tinyasr.wasm
# relaxed SIMD (its int8 dot product for the int4 layers; the same results): -relaxed.wasm, which the page uses where
# the browser has it
RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release --target wasm32-unknown-unknown \
  --target-dir target/relaxed || exit 1
cp target/relaxed/wasm32-unknown-unknown/release/tinyasr_web.wasm ../tinyasr-relaxed.wasm
# memory: 64 MiB at start, up to 1 GiB (the page creates it with the same limits); the workers set their own stack
# pointer and thread-local storage (__wasm_init_tls)
MT="-C target-feature=+simd128,+atomics,+bulk-memory,+mutable-globals -C link-arg=--shared-memory -C link-arg=--import-memory"
MT="$MT -C link-arg=--initial-memory=67108864 -C link-arg=--max-memory=1073741824"
for e in __wasm_init_tls __tls_size __tls_align __stack_pointer; do MT="$MT -C link-arg=--export=$e"; done
RUSTFLAGS="$MT" cargo +nightly build -Z build-std=std,panic_abort --release --target wasm32-unknown-unknown \
  --target-dir target/mt || exit 1
cp target/mt/wasm32-unknown-unknown/release/tinyasr_web.wasm ../tinyasr-mt.wasm
RUSTFLAGS="${MT/+simd128/+simd128,+relaxed-simd}" cargo +nightly build -Z build-std=std,panic_abort --release \
  --target wasm32-unknown-unknown --target-dir target/mt-relaxed || exit 1
cp target/mt-relaxed/wasm32-unknown-unknown/release/tinyasr_web.wasm ../tinyasr-mt-relaxed.wasm
# Optional: TINYLID_DIR=../tinylid web/build.sh (dkaraush/tinylid at ddfa3e8 or later).
# Its C handle is private. Add the worker binding inside ffi in a temporary copy, leaving the checkout alone.
if [[ -n "$TINYLID_DIR" ]]; then
  lid=$(mktemp -d target/tinylid.XXXXXXXX)
  trap 'rm -rf "$lid"' EXIT
  git -C "$TINYLID_DIR" archive HEAD Cargo.toml src | tar -x -C "$lid"
  mkdir -p "$lid/src/ffi"
  cp ../tinylid-web.rs "$lid/src/ffi/web.rs"
  printf '\n#[cfg(target_feature = "atomics")]\nmod web;\n' >> "$lid/src/ffi.rs"
  args=(--manifest-path "$lid/Cargo.toml" --features wasm --release --target wasm32-unknown-unknown)
  RUSTFLAGS="-C target-feature=+simd128" cargo rustc "${args[@]}" --target-dir target/lid --crate-type cdylib
  cp target/lid/wasm32-unknown-unknown/release/tinylid.wasm ../tinylid.wasm
  RUSTFLAGS="$MT" cargo +nightly rustc -Z build-std=std,panic_abort "${args[@]}" --target-dir target/mt --crate-type cdylib
  cp target/mt/wasm32-unknown-unknown/release/tinylid.wasm ../tinylid-mt.wasm
fi
ls -la ../tiny*.wasm
