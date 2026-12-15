pub(crate) mod evex_fp;
pub(crate) mod evex_int;
pub(crate) mod fp;
pub(crate) mod int;
pub(crate) mod opmask;

use crate::arch::cpu::Cpu;
use crate::arch::float::{
    MXCSR_DE, MXCSR_IE, MXCSR_OE, MXCSR_PE, MXCSR_RC_MASK, MXCSR_RC_SHIFT, MXCSR_UE, MXCSR_ZE,
};
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::Outcome;

pub(crate) const GENERAL_PROTECTION: u8 = 13;
pub(crate) const INVALID_OPCODE: u8 = 6;
pub(crate) const SIMD_EXCEPTION: u8 = 19;

const OSXMMEXCPT: u64 = 1 << 10;
const OSXSAVE: u64 = 1 << 18;
const PRE_FLAGS: u32 = MXCSR_IE | MXCSR_DE | MXCSR_ZE;
const POST_FLAGS: u32 = MXCSR_OE | MXCSR_UE | MXCSR_PE;

const AVX512_XCR0: u64 = 0xE6;
const MXCSR_MASKS: u32 = 0x1F80;

#[inline(always)]
pub(crate) fn require_avx<D>(engine: &mut Engine<D>) -> Outcome {
    if engine.cpu.control[4] & OSXSAVE != 0 && engine.cpu.xcr0 & 6 == 6 {
        Ok(())
    } else {
        Err(engine.interrupt(INVALID_OPCODE))
    }
}

#[inline(always)]
pub(crate) fn require_avx512<D>(engine: &mut Engine<D>) -> Outcome {
    if engine.cpu.control[4] & OSXSAVE != 0 && engine.cpu.xcr0 & AVX512_XCR0 == AVX512_XCR0 {
        Ok(())
    } else {
        Err(engine.interrupt(INVALID_OPCODE))
    }
}

#[inline(always)]
pub(crate) fn evex_mask_bits(cpu: &Cpu, evex: u8) -> u64 {
    let reg = (evex & 7) as usize;
    if reg == 0 {
        u64::MAX
    } else {
        cpu.k[reg]
    }
}

#[inline(always)]
pub(crate) fn evex_zeroing(evex: u8) -> bool {
    evex & 8 != 0
}

#[inline(always)]
pub(crate) fn evex_broadcast(evex: u8) -> bool {
    evex & 16 != 0
}

#[inline(always)]
pub(crate) fn evex_sae(evex: u8) -> bool {
    evex >> 5 != 0
}

#[inline(always)]
pub(crate) fn mxcsr_evex(cpu: &Cpu, evex: u8) -> u32 {
    let mut local = cpu.mxcsr & !0x3F;
    let mode = evex >> 5;
    if mode != 0 {
        local |= MXCSR_MASKS;
        if mode <= 4 {
            local = (local & !MXCSR_RC_MASK) | (u32::from(mode - 1) << MXCSR_RC_SHIFT);
        }
    }
    local
}

#[inline(always)]
pub(crate) fn commit_mxcsr_evex<D>(engine: &mut Engine<D>, local: u32, evex: u8) -> Outcome {
    if evex_sae(evex) {
        Ok(())
    } else {
        commit_mxcsr(engine, local)
    }
}

#[inline(always)]
pub(crate) fn mxcsr_scratch(cpu: &Cpu) -> u32 {
    cpu.mxcsr & !0x3F
}

#[inline(always)]
pub(crate) fn commit_mxcsr<D>(engine: &mut Engine<D>, local: u32) -> Outcome {
    let raised = local & 0x3F;
    if raised == 0 {
        return Ok(());
    }
    let original = engine.cpu.mxcsr;
    let unmasked = (!(original >> 7)) & 0x3F;
    let pre = raised & PRE_FLAGS;
    if pre & unmasked != 0 {
        engine.cpu.mxcsr = original | pre;
        let vector = if engine.cpu.control[4] & OSXMMEXCPT != 0 {
            SIMD_EXCEPTION
        } else {
            INVALID_OPCODE
        };
        return Err(engine.interrupt(vector));
    }
    engine.cpu.mxcsr = original | raised;
    if raised & POST_FLAGS & unmasked != 0 {
        let vector = if engine.cpu.control[4] & OSXMMEXCPT != 0 {
            SIMD_EXCEPTION
        } else {
            INVALID_OPCODE
        };
        return Err(engine.interrupt(vector));
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn xmm(cpu: &Cpu, slot: u8) -> u128 {
    cpu.zmm[(slot & 31) as usize][0]
}

#[inline(always)]
pub(crate) fn set_xmm<const VEX: bool>(cpu: &mut Cpu, slot: u8, value: u128) {
    let target = &mut cpu.zmm[(slot & 31) as usize];
    if VEX {
        *target = [value, 0, 0, 0];
    } else {
        target[0] = value;
    }
}

#[inline(always)]
pub(crate) fn ymm(cpu: &Cpu, slot: u8) -> [u128; 2] {
    let value = cpu.zmm[(slot & 31) as usize];
    [value[0], value[1]]
}

#[inline(always)]
pub(crate) fn set_ymm(cpu: &mut Cpu, slot: u8, value: [u128; 2]) {
    cpu.zmm[(slot & 31) as usize] = [value[0], value[1], 0, 0];
}

#[inline(always)]
pub(crate) fn zmm(cpu: &Cpu, slot: u8) -> [u128; 4] {
    cpu.zmm[(slot & 31) as usize]
}

#[inline(always)]
pub(crate) fn set_zmm(cpu: &mut Cpu, slot: u8, value: [u128; 4]) {
    cpu.zmm[(slot & 31) as usize] = value;
}

#[inline(always)]
pub(crate) fn evex_full(count: usize) -> u64 {
    u64::MAX.checked_shr(64 - count as u32).unwrap_or(0)
}

#[inline(always)]
pub(crate) fn evex_tuple(mut active: u64, count: usize) -> u64 {
    let mut tuple = 0;
    while active != 0 {
        tuple |= active & evex_full(count);
        active >>= count;
    }
    tuple
}

pub(crate) fn clip(value: [u128; 4], bits: u32) -> [u128; 4] {
    std::array::from_fn(|i| {
        let low = i as u32 * 128;
        match bits.saturating_sub(low) {
            0 => 0,
            kept @ 1..=127 => value[i] & u128::MAX >> (128 - kept),
            _ => value[i],
        }
    })
}

pub(crate) fn to_bytes(value: [u128; 4]) -> [u8; 64] {
    let mut bytes = [0; 64];
    for (chunk, lane) in bytes.as_chunks_mut::<16>().0.iter_mut().zip(value) {
        *chunk = lane.to_le_bytes();
    }
    bytes
}

pub(crate) fn from_bytes(bytes: &[u8]) -> [u128; 4] {
    let mut padded = [0; 64];
    padded[..bytes.len()].copy_from_slice(bytes);
    let (chunks, _) = padded.as_chunks::<16>();
    std::array::from_fn(|i| u128::from_le_bytes(chunks[i]))
}

pub(crate) fn evex_fetch<D>(engine: &mut Engine<D>, address: u64, buffer: &mut [u8]) -> Outcome {
    macro_rules! sized {
        ($($n:literal)*) => {
            match buffer.len() {
                $($n => buffer.copy_from_slice(&engine.read::<$n>(address)?),)*
                _ => engine.guest_read(address, buffer)?,
            }
        };
    }
    sized!(1 2 4 8 16 32 64);
    Ok(())
}

pub(crate) fn evex_put<D>(engine: &mut Engine<D>, address: u64, data: &[u8]) -> Outcome {
    let mut low = [0; 8];
    let size = data.len().min(8);
    low[..size].copy_from_slice(&data[..size]);
    let value = u64::from_le_bytes(low);
    macro_rules! sized {
        ($($n:literal)*) => {
            match data.len() {
                $($n => engine.write::<$n>(address, data.try_into().unwrap(), value),)*
                _ => engine.guest_write(address, data, value as i64),
            }
        };
    }
    sized!(1 2 4 8 16 32 64)
}

pub(crate) fn evex_load_masked<D>(
    engine: &mut Engine<D>,
    address: u64,
    granule: usize,
    count: usize,
    active: u64,
) -> Result<[u128; 4], Trap> {
    let mut buffer = [0; 64];
    if active != 0 && active == evex_full(count) {
        evex_fetch(engine, address, &mut buffer[..granule * count])?;
    } else {
        for i in (0..count).filter(|i| active >> i & 1 != 0) {
            let at = address.wrapping_add((i * granule) as u64) & engine.cpu.linear_mask;
            evex_fetch(engine, at, &mut buffer[i * granule..][..granule])?;
        }
    }
    Ok(from_bytes(&buffer))
}

pub(crate) fn evex_store_masked<D>(
    engine: &mut Engine<D>,
    address: u64,
    data: &[u8],
    granule: usize,
    active: u64,
) -> Outcome {
    let count = data.len() / granule;
    if active != 0 && active == evex_full(count) {
        return evex_put(engine, address, data);
    }
    let elements = || (0..count).filter(|i| active >> i & 1 != 0);
    for i in elements() {
        let at = address.wrapping_add((i * granule) as u64) & engine.cpu.linear_mask;
        engine.check_access(at, granule, true)?;
    }
    for i in elements() {
        let at = address.wrapping_add((i * granule) as u64) & engine.cpu.linear_mask;
        evex_put(engine, at, &data[i * granule..][..granule])?;
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn read_m128<D, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Result<u128, Trap> {
    let address = engine.linear(op);
    if ALIGNED && address & 0xF != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    Ok(u128::from_le_bytes(engine.read(address)?))
}

#[inline(always)]
pub(crate) fn write_m128<D, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
    value: u128,
) -> Outcome {
    let address = engine.linear(op);
    if ALIGNED && address & 0xF != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    engine.write(address, value.to_le_bytes(), value as u64)
}

#[inline(always)]
pub(crate) fn read_m256<D, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Result<[u128; 2], Trap> {
    let address = engine.linear(op);
    if ALIGNED && address & 0x1F != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    let bytes: [u8; 32] = engine.read(address)?;
    let (low, high) = bytes.split_at(16);
    Ok([
        u128::from_le_bytes(low.try_into().unwrap()),
        u128::from_le_bytes(high.try_into().unwrap()),
    ])
}

#[inline(always)]
pub(crate) fn write_m256<D, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
    value: [u128; 2],
) -> Outcome {
    let address = engine.linear(op);
    if ALIGNED && address & 0x1F != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    let mut bytes = [0u8; 32];
    bytes[..16].copy_from_slice(&value[0].to_le_bytes());
    bytes[16..].copy_from_slice(&value[1].to_le_bytes());
    engine.write(address, bytes, value[0] as u64)
}

#[inline(always)]
pub(crate) fn read_m64<D>(engine: &mut Engine<D>, op: &Op<D>) -> Result<u64, Trap> {
    let address = engine.linear(op);
    Ok(u64::from_le_bytes(engine.read(address)?))
}

#[inline(always)]
pub(crate) fn write_m64<D>(engine: &mut Engine<D>, op: &Op<D>, value: u64) -> Outcome {
    let address = engine.linear(op);
    engine.write(address, value.to_le_bytes(), value)
}

#[inline(always)]
pub(crate) fn read_m32<D>(engine: &mut Engine<D>, op: &Op<D>) -> Result<u32, Trap> {
    let address = engine.linear(op);
    Ok(u32::from_le_bytes(engine.read(address)?))
}

#[inline(always)]
pub(crate) fn write_m32<D>(engine: &mut Engine<D>, op: &Op<D>, value: u32) -> Outcome {
    let address = engine.linear(op);
    engine.write(address, value.to_le_bytes(), value.into())
}

#[inline(always)]
pub(crate) fn read_m16<D>(engine: &mut Engine<D>, op: &Op<D>) -> Result<u16, Trap> {
    let address = engine.linear(op);
    Ok(u16::from_le_bytes(engine.read(address)?))
}

#[inline(always)]
pub(crate) fn write_m16<D>(engine: &mut Engine<D>, op: &Op<D>, value: u16) -> Outcome {
    let address = engine.linear(op);
    engine.write(address, value.to_le_bytes(), value.into())
}

#[inline(always)]
pub(crate) fn read_m8<D>(engine: &mut Engine<D>, op: &Op<D>) -> Result<u8, Trap> {
    let address = engine.linear(op);
    Ok(u8::from_le_bytes(engine.read(address)?))
}

#[inline(always)]
pub(crate) fn src128<D, const MEM: bool, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Result<u128, Trap> {
    if MEM {
        read_m128::<D, ALIGNED>(engine, op)
    } else {
        Ok(xmm(&engine.cpu, op.third))
    }
}

#[inline(always)]
pub(crate) fn src256<D, const MEM: bool, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Result<[u128; 2], Trap> {
    if MEM {
        read_m256::<D, ALIGNED>(engine, op)
    } else {
        Ok(ymm(&engine.cpu, op.third))
    }
}

#[inline(always)]
pub(crate) fn src64<D, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Result<u64, Trap> {
    if MEM {
        read_m64(engine, op)
    } else {
        Ok(xmm(&engine.cpu, op.third) as u64)
    }
}

#[inline(always)]
pub(crate) fn to_u32x4(value: u128) -> [u32; 4] {
    std::array::from_fn(|i| (value >> (i as u32 * 32)) as u32)
}

#[inline(always)]
pub(crate) fn from_u32x4(lanes: [u32; 4]) -> u128 {
    lanes.iter().enumerate().fold(0, |value, (i, &lane)| {
        value | u128::from(lane) << (i as u32 * 32)
    })
}

#[inline(always)]
pub(crate) fn binary_128_256<
    D,
    const VEX: bool,
    const WIDE: bool,
    const MEM: bool,
    const ALIGNED: bool,
>(
    engine: &mut Engine<D>,
    op: &Op<D>,
    mut f: impl FnMut(u128, u128, &mut u32) -> u128,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    if WIDE {
        let right = src256::<D, MEM, ALIGNED>(engine, op)?;
        let left = ymm(&engine.cpu, op.second);
        let value = [
            f(left[0], right[0], &mut mxcsr),
            f(left[1], right[1], &mut mxcsr),
        ];
        commit_mxcsr(engine, mxcsr)?;
        set_ymm(&mut engine.cpu, op.first, value);
    } else {
        let right = src128::<D, MEM, ALIGNED>(engine, op)?;
        let left = xmm(&engine.cpu, op.second);
        let value = f(left, right, &mut mxcsr);
        commit_mxcsr(engine, mxcsr)?;
        set_xmm::<VEX>(&mut engine.cpu, op.first, value);
    }
    Ok(())
}
