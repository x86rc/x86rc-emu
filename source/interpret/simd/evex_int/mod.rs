pub(crate) mod access;
pub(crate) mod gather;
pub(crate) mod ops;

use crate::arch::cpu::Cpu;
use crate::arch::flags::mask;
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::Outcome;
use crate::interpret::simd::int::Lane;
use crate::interpret::simd::{
    clip, evex_broadcast, evex_fetch, evex_full, evex_load_masked, evex_mask_bits, evex_zeroing,
    from_bytes, read_m128, require_avx512, xmm, zmm, GENERAL_PROTECTION,
};

#[derive(Clone, Copy)]
pub(crate) struct Args {
    pub d: [u128; 4],
    pub a: [u128; 4],
    pub b: [u128; 4],
    pub imm: u8,
    pub width: u8,
}

impl Args {
    #[inline(always)]
    pub(crate) fn count(&self, bits: u32) -> u32 {
        (128 << self.width) / bits
    }
}

pub(crate) trait Vector {
    const BITS: u32;
    const SUPPRESS: bool = true;
    const ALIGNED: bool = false;

    fn apply(s: Args) -> [u128; 4];
}

pub(crate) trait Test {
    const BITS: u32;

    fn test(a: [u128; 4], b: [u128; 4], imm: u8, count: u32) -> u64;
}

#[inline(always)]
pub(crate) fn width<D>(op: &Op<D>) -> u8 {
    op.extra & 3
}

#[inline(always)]
pub(crate) fn elements<D>(op: &Op<D>, bits: u32) -> u32 {
    (128 << width(op)) / bits
}

#[inline(always)]
pub(crate) fn active(cpu: &Cpu, evex: u8, count: u32) -> u64 {
    evex_mask_bits(cpu, evex) & evex_full(count as usize)
}

#[inline(always)]
pub(crate) fn sx(value: u64, bits: u32) -> i64 {
    ((value << (64 - bits)) as i64) >> (64 - bits)
}

#[inline(always)]
pub(crate) fn get(value: &[u128; 4], bits: u32, index: u32) -> u64 {
    let bit = index * bits;
    (value[(bit / 128) as usize] >> (bit % 128)) as u64 & mask(bits)
}

#[inline(always)]
pub(crate) fn set(value: &mut [u128; 4], bits: u32, index: u32, element: u64) {
    let bit = index * bits;
    let shift = bit % 128;
    let field = u128::from(mask(bits)) << shift;
    let lane = &mut value[(bit / 128) as usize];
    *lane = (*lane & !field) | (u128::from(element) << shift & field);
}

#[inline(always)]
pub(crate) fn generate(bits: u32, count: u32, f: impl Fn(u32) -> u64) -> [u128; 4] {
    let mut value = [0; 4];
    for i in 0..count {
        set(&mut value, bits, i, f(i));
    }
    value
}

pub(crate) fn load<D>(
    engine: &mut Engine<D>,
    op: &Op<D>,
    bytes: usize,
    granule: usize,
    active: u64,
    aligned: bool,
) -> Result<[u128; 4], Trap> {
    if active == 0 {
        return Ok([0; 4]);
    }
    let address = engine.linear(op);
    if aligned && address & (bytes as u64 - 1) != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    if !evex_broadcast(op.evex) {
        return evex_load_masked(engine, address, granule, bytes / granule, active);
    }
    let mut buffer = [0; 64];
    let size = if op.extra & 4 != 0 { 8 } else { 4 };
    evex_fetch(engine, address, &mut buffer[..size])?;
    for start in (size..bytes).step_by(size) {
        buffer.copy_within(..size, start);
    }
    Ok(from_bytes(&buffer))
}

#[inline(always)]
pub(crate) fn source<D, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
    bits: u32,
    suppress: bool,
    aligned: bool,
) -> Result<[u128; 4], Trap> {
    if !MEM {
        return Ok(zmm(&engine.cpu, op.third));
    }
    let count = elements(op, bits);
    let active = if suppress {
        active(&engine.cpu, op.evex, count)
    } else {
        evex_full(count as usize)
    };
    load(
        engine,
        op,
        16 << width(op),
        bits as usize / 8,
        active,
        aligned,
    )
}

pub(crate) fn commit<D>(
    cpu: &mut Cpu,
    op: &Op<D>,
    bits: u32,
    count: u32,
    value: [u128; 4],
    old: [u128; 4],
) {
    let enabled = active(cpu, op.evex, count);
    let mut out = value;
    if enabled != evex_full(count as usize) {
        let old = if evex_zeroing(op.evex) { [0; 4] } else { old };
        for i in (0..count).filter(|i| enabled >> i & 1 == 0) {
            set(&mut out, bits, i, get(&old, bits, i));
        }
    }
    cpu.zmm[(op.first & 31) as usize] = clip(out, bits * count);
}

pub(crate) fn binary<D, T: Vector, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let b = source::<D, MEM>(engine, op, T::BITS, T::SUPPRESS, T::ALIGNED)?;
    let cpu = &mut engine.cpu;
    let d = zmm(cpu, op.first);
    let s = Args {
        d,
        a: zmm(cpu, op.second),
        b,
        imm: op.immediate as u8,
        width: width(op),
    };
    commit(cpu, op, T::BITS, s.count(T::BITS), T::apply(s), d);
    Ok(())
}

pub(crate) fn shift<D, L: Lane, const BITS: u32, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = if MEM {
        read_m128::<D, false>(engine, op)?
    } else {
        xmm(&engine.cpu, op.third)
    };
    let cpu = &mut engine.cpu;
    let value = zmm(cpu, op.second).map(|lane| L::apply(lane, count, 0));
    let old = zmm(cpu, op.first);
    commit(cpu, op, BITS, elements(op, BITS), value, old);
    Ok(())
}

pub(crate) fn blend<D, const BITS: u32, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let b = source::<D, MEM>(engine, op, BITS, true, false)?;
    let cpu = &mut engine.cpu;
    let a = zmm(cpu, op.second);
    commit(cpu, op, BITS, elements(op, BITS), b, a);
    Ok(())
}

pub(crate) fn compare<D, T: Test, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let b = source::<D, MEM>(engine, op, T::BITS, true, false)?;
    let count = elements(op, T::BITS);
    let cpu = &mut engine.cpu;
    let bits = T::test(zmm(cpu, op.second), b, op.immediate as u8, count);
    cpu.k[(op.first & 7) as usize] = bits & active(cpu, op.evex, count);
    Ok(())
}
