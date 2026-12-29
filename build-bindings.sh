
#!/usr/bin/env bash
set -e

cargo build --release --manifest-path bindings/c/Cargo.toml

mkdir -p build

cp artifacts/release/libx86rc_emu_c.so build/ 2>/dev/null || true
cp artifacts/release/libx86rc_emu_c.dylib build/ 2>/dev/null || true
cp artifacts/release/libx86rc_emu_c.a build/ 2>/dev/null || true
cp artifacts/release/x86rc_emu_c.dll.lib build/ 2>/dev/null || true
cp artifacts/release/x86rc_emu_c.lib build/ 2>/dev/null || true
cp bindings/c/include/x86rc_emu.h build/

echo "Build artifacts:"
ls -lh build/
