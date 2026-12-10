# x86rc-emu<br>[![@x86rc](https://img.shields.io/badge/%40x86rc-000000?style=flat&logo=x&logoColor=white)](https://x.com/x86rc)

A blazing fast x86 (64-bit, 32-bit) emulator written in rust, purpose built for unpacking and deobfuscation.

![VMProtect unpack time, Unicorn vs x86rc-emu](assets/benchmark.svg)

Replacement for [Unicorn](https://github.com/unicorn-engine/unicorn) in [vmp-lazy-unpack](https://github.com/x86rc/vmp-lazy-unpack) & [unthemidator](https://github.com/x86rc/unthemidator).
This is early, we plan to expand the emulator as our public projects demand.

## The why

Unicorn is built on top of a full system emulator (QEMU), we found it too slow for our workflows. We wanted something lightweight that is shaped around deobfuscation.

- Code is decoded once into blocks which are cached and chained together. Unexplored code runs 6x faster than Unicorn on average.
- A hook only costs on the pages it covers. In Unicorn a single memory hook slows all memory access by 30%.
- Covers x86/x86-64 through AVX-512, including x87, MMX, SSE, AVX2, FMA, AES, GFNI, BMI1/2, and ADX.
- Replaces Unicorn with minimal changes.

## Usage

Add it to your `Cargo.toml`:

```toml
x86rc-emu = { git = "https://github.com/x86rc/x86rc-emu" }
```

```rust
let mut emu = Engine::new(Mode::Bits64, ());
emu.mem_map(0x1000, 0x1000, Permission::ALL)?;
emu.mem_write(0x1000, &code)?;
emu.reg_write(Register::Rax, 41)?;
emu.emu_start(0x1000, Some(0x1000 + code.len() as u64), None, None)?;
```

## C bindings

To build the bindings you need the rust toolchain then run:

```powershell
.\build-bindings.ps1
```

This puts `x86rc_emu.h`, `x86rc_emu_c.dll`, `x86rc_emu_c.dll.lib` and the static `x86rc_emu_c.lib` in `build`.

When using the static lib also link `ntdll.lib`.

## Limitations

- Unimplemented extensions such as AVX-512 FP16 and SHA hit the unsupported instruction hook.
- This is not a system emulator, there is no virtual memory translation. Interrupts and exceptions are forwarded to a hook.
- This is deobfuscation focused and does not cover all of Unicorn's features.

---

<p align="center">
  Want to chat about deobfuscation or reverse engineering?<br><br>
  <a href="https://discord.gg/Dvcj2qQVsg">
    <img src="https://img.shields.io/badge/Find%20us%20here%20too-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="Find us here too">
  </a>
</p>
