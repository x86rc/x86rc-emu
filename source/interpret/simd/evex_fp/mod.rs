pub(crate) mod convert;
pub(crate) mod transfer;

use crate::arch::flags::LazyFlags;
use crate::arch::float512::{
    dpbf16_f32, fixupimm_f32, fixupimm_f64, fpclass_f32, fpclass_f64, getexp_f32, getexp_f64,
    getmant_f32, getmant_f64, range_f32, range_f64, rcp14_f32, rcp14_f64, reduce_f32, reduce_f64,
    rndscale_f32, rndscale_f64, rsqrt14_f32, rsqrt14_f64, scalef_f32, scalef_f64,
};
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::Outcome;
use crate::interpret::simd::fp::arith::MADDSUB;
use crate::interpret::simd::fp::Real;
use crate::interpret::simd::{
    commit_mxcsr_evex, evex_broadcast, evex_full, evex_load_masked, evex_mask_bits, evex_tuple,
    evex_zeroing, mxcsr_evex, require_avx512, set_zmm, zmm, GENERAL_PROTECTION,
};

pub(crate) type Zmm = [u128; 4];

pub(crate) const ADD: u8 = 0;
pub(crate) const SUB: u8 = 1;
pub(crate) const MUL: u8 = 2;
pub(crate) const DIV: u8 = 3;
pub(crate) const MIN: u8 = 4;
pub(crate) const MAX: u8 = 5;
pub(crate) const SQRT: u8 = 6;
pub(crate) const AND: u8 = 7;
pub(crate) const ANDN: u8 = 8;
pub(crate) const OR: u8 = 9;
pub(crate) const XOR: u8 = 10;
pub(crate) const FMA: u8 = 11;
pub(crate) const RCP14: u8 = 12;
pub(crate) const RSQRT14: u8 = 13;
pub(crate) const SCALEF: u8 = 14;
pub(crate) const GETEXP: u8 = 15;
pub(crate) const GETMANT: u8 = 16;
pub(crate) const RNDSCALE: u8 = 17;
pub(crate) const REDUCE: u8 = 18;
pub(crate) const RANGE: u8 = 19;
pub(crate) const FIXUPIMM: u8 = 20;
pub(crate) const DPBF16: u8 = 21;
pub(crate) const MOV: u8 = 22;
pub(crate) const MOVA: u8 = 23;
pub(crate) const BLENDM: u8 = 24;
pub(crate) const CMP: u8 = 25;
pub(crate) const SHUF: u8 = 32;
pub(crate) const UNPCKL: u8 = 33;
pub(crate) const UNPCKH: u8 = 34;
pub(crate) const PERMIL: u8 = 35;
pub(crate) const PERMILV: u8 = 36;
pub(crate) const PERM: u8 = 37;
pub(crate) const PERMQ: u8 = 38;
pub(crate) const PERMI2: u8 = 39;
pub(crate) const PERMT2: u8 = 40;
pub(crate) const SHUFF: u8 = 41;
pub(crate) const SLDUP: u8 = 42;
pub(crate) const SHDUP: u8 = 43;
pub(crate) const DDUP: u8 = 44;
pub(crate) const EXTRACT: u8 = 45;
pub(crate) const INSERT: u8 = 46;
pub(crate) const BCAST: u8 = 47;

pub(crate) trait Wide: Real {
    fn rcp14(self, mxcsr: u32) -> Self;
    fn rsqrt14(self, mxcsr: u32) -> Self;
    fn scalef(self, other: Self, mxcsr: &mut u32) -> Self;
    fn getexp(self, mxcsr: &mut u32) -> Self;
    fn getmant(self, imm8: u8, mxcsr: &mut u32) -> Self;
    fn rndscale(self, imm8: u8, mxcsr: &mut u32) -> Self;
    fn reduce(self, imm8: u8, mxcsr: &mut u32) -> Self;
    fn range(self, other: Self, imm8: u8, mxcsr: &mut u32) -> Self;
    fn fpclass(self, imm8: u8, mxcsr: u32) -> bool;
    fn fixupimm(self, src: Self, table: Self, imm8: u8, mxcsr: &mut u32) -> Self;
}

macro_rules! wide {
    ($t:ty, $rcp:ident, $rsqrt:ident, $scalef:ident, $getexp:ident, $getmant:ident,
     $rndscale:ident, $reduce:ident, $range:ident, $fpclass:ident, $fixupimm:ident) => {
        impl Wide for $t {
            fn rcp14(self, mxcsr: u32) -> Self {
                $rcp(self, mxcsr)
            }

            fn rsqrt14(self, mxcsr: u32) -> Self {
                $rsqrt(self, mxcsr)
            }

            fn scalef(self, other: Self, mxcsr: &mut u32) -> Self {
                $scalef(self, other, mxcsr)
            }

            fn getexp(self, mxcsr: &mut u32) -> Self {
                $getexp(self, mxcsr)
            }

            fn getmant(self, imm8: u8, mxcsr: &mut u32) -> Self {
                $getmant(self, imm8, mxcsr)
            }

            fn rndscale(self, imm8: u8, mxcsr: &mut u32) -> Self {
                $rndscale(self, imm8, mxcsr)
            }

            fn reduce(self, imm8: u8, mxcsr: &mut u32) -> Self {
                $reduce(self, imm8, mxcsr)
            }

            fn range(self, other: Self, imm8: u8, mxcsr: &mut u32) -> Self {
                $range(self, other, imm8, mxcsr)
            }

            fn fpclass(self, imm8: u8, mxcsr: u32) -> bool {
                $fpclass(self, imm8, mxcsr)
            }

            fn fixupimm(self, src: Self, table: Self, imm8: u8, mxcsr: &mut u32) -> Self {
                $fixupimm(self, src, table, imm8, mxcsr)
            }
        }
    };
}

wide!(
    u32,
    rcp14_f32,
    rsqrt14_f32,
    scalef_f32,
    getexp_f32,
    getmant_f32,
    rndscale_f32,
    reduce_f32,
    range_f32,
    fpclass_f32,
    fixupimm_f32
);
wide!(
    u64,
    rcp14_f64,
    rsqrt14_f64,
    scalef_f64,
    getexp_f64,
    getmant_f64,
    rndscale_f64,
    reduce_f64,
    range_f64,
    fpclass_f64,
    fixupimm_f64
);

fn bytes<T: Real>() -> usize {
    T::BITS as usize / 8
}

pub(crate) fn raw(value: &Zmm, index: usize, size: usize) -> u64 {
    let bit = index * size * 8;
    (value[(bit / 128) & 3] >> (bit % 128)) as u64 & (u64::MAX >> (64 - size * 8))
}

pub(crate) fn set(value: &mut Zmm, index: usize, size: usize, lane: u64) {
    let bit = index * size * 8;
    let ones = u128::from(u64::MAX >> (64 - size * 8));
    let target = &mut value[(bit / 128) & 3];
    *target = *target & !(ones << (bit % 128)) | (u128::from(lane) & ones) << (bit % 128);
}

fn get<T: Real>(value: &Zmm, index: usize) -> T {
    T::cast(raw(value, index, bytes::<T>()).into())
}

fn put<T: Real>(value: &mut Zmm, index: usize, lane: T) {
    set(value, index, bytes::<T>(), lane.raw() as u64);
}

pub(crate) fn splat(lane: u64, size: usize, count: usize) -> Zmm {
    let mut value = [0; 4];
    for index in 0..count {
        set(&mut value, index, size, lane);
    }
    value
}

fn source<D, T: Real, const OP: u8, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
    count: usize,
    active: u64,
) -> Result<Zmm, Trap> {
    if !MEM {
        return Ok(zmm(&engine.cpu, op.third));
    }
    let elementwise = OP < SHUF || OP == BCAST;
    if elementwise && active == 0 {
        return Ok([0; 4]);
    }
    let size = bytes::<T>();
    let address = engine.linear(op);
    if OP == MOVA && address & (count * size - 1) as u64 != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    if evex_broadcast(op.evex) {
        let lane = evex_load_masked(engine, address, size, 1, 1)?;
        return Ok(splat(raw(&lane, 0, size), size, count));
    }
    let aux = usize::from((op.immediate >> 8) as u8);
    let (count, active) = match OP {
        BCAST => (aux, evex_tuple(active, aux)),
        INSERT => (aux, evex_full(aux)),
        DDUP if count == 2 => (1, 1),
        _ if elementwise => (count, active),
        _ => (count, evex_full(count)),
    };
    evex_load_masked(engine, address, size, count, active)
}

fn lane<T: Wide, const OP: u8>(
    [a, b, d]: [&Zmm; 3],
    index: usize,
    count: usize,
    immediate: u64,
    mxcsr: &mut u32,
) -> T {
    let (x, y, z) = (get::<T>(a, index), get::<T>(b, index), get::<T>(d, index));
    let (imm8, aux) = (immediate as u8, usize::from((immediate >> 8) as u8));
    let per = 16 / bytes::<T>();
    let (base, offset) = (index / per * per, index % per);
    let number = |lane: T| lane.raw() as usize;
    match OP {
        ADD => x.add(y, mxcsr),
        SUB => x.sub(y, mxcsr),
        MUL => x.mul(y, mxcsr),
        DIV => x.div(y, mxcsr),
        MIN => x.minimum(y, mxcsr),
        MAX => x.maximum(y, mxcsr),
        SQRT => y.sqrt(mxcsr),
        AND => T::cast(x.raw() & y.raw()),
        ANDN => T::cast(!x.raw() & y.raw()),
        OR => T::cast(x.raw() | y.raw()),
        XOR => T::cast(x.raw() ^ y.raw()),
        FMA => {
            let kind = aux as u8 & 15;
            let (p, q, r) = match aux >> 4 {
                0 => (z, y, x),
                1 => (x, z, y),
                _ => (x, y, z),
            };
            let negate = if kind < MADDSUB {
                kind & 1 != 0
            } else {
                index.is_multiple_of(2) == (kind == MADDSUB)
            };
            p.fma(q, r, kind & 2 != 0, negate, mxcsr)
        }
        RCP14 => y.rcp14(*mxcsr),
        RSQRT14 => y.rsqrt14(*mxcsr),
        SCALEF => x.scalef(y, mxcsr),
        GETEXP => y.getexp(mxcsr),
        GETMANT => y.getmant(imm8, mxcsr),
        RNDSCALE => y.rndscale(imm8, mxcsr),
        REDUCE => y.reduce(imm8, mxcsr),
        RANGE => x.range(y, imm8, mxcsr),
        FIXUPIMM => z.fixupimm(x, y, imm8, mxcsr),
        DPBF16 => T::cast(dpbf16_f32(z.raw() as u32, x.raw() as u32, y.raw() as u32).into()),
        SHUF if per == 4 => get(
            if offset < 2 { a } else { b },
            base + usize::from(imm8 >> (2 * offset) & 3),
        ),
        SHUF => get(
            if offset == 0 { a } else { b },
            base + usize::from(imm8 >> (index & 7) & 1),
        ),
        UNPCKL | UNPCKH => {
            let high = if OP == UNPCKH { per / 2 } else { 0 };
            get(
                if offset % 2 == 0 { a } else { b },
                base + high + offset / 2,
            )
        }
        PERMIL if per == 4 => get(b, base + usize::from(imm8 >> (2 * offset) & 3)),
        PERMIL => get(b, base + usize::from(imm8 >> (index & 7) & 1)),
        PERMILV if per == 4 => get(a, base + (number(y) & 3)),
        PERMILV => get(a, base + (number(y) >> 1 & 1)),
        PERM => get(b, number(x) & (count - 1)),
        PERMQ => get(b, index & !3 | usize::from(imm8 >> (2 * (index & 3)) & 3)),
        PERMI2 | PERMT2 => {
            let (select, table) = if OP == PERMI2 { (z, a) } else { (x, d) };
            let select = number(select) & (2 * count - 1);
            if select < count {
                get(table, select)
            } else {
                get(b, select - count)
            }
        }
        SHUFF => {
            let (chunk, chunks) = (index / per, count / per);
            let pick = if chunks == 4 {
                imm8 >> (2 * chunk) & 3
            } else {
                imm8 >> chunk & 1
            };
            get(
                if chunk < chunks / 2 { a } else { b },
                usize::from(pick) * per + offset,
            )
        }
        SLDUP | DDUP => get(b, index & !1),
        SHDUP => get(b, index | 1),
        EXTRACT => get(b, usize::from(imm8) * count + index),
        INSERT => {
            let start = usize::from(imm8) * aux;
            if (start..start + aux).contains(&index) {
                get(b, index - start)
            } else {
                x
            }
        }
        BCAST => get(b, index % aux),
        _ => y,
    }
}

pub(crate) fn packed<D, T: Wide, const OP: u8, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = usize::from(op.extra);
    let active = evex_mask_bits(&engine.cpu, op.evex) & evex_full(count);
    let b = source::<D, T, OP, MEM>(engine, op, count, active)?;
    let cpu = &engine.cpu;
    let (a, d) = (zmm(cpu, op.second), zmm(cpu, op.first));
    let old = if OP == BLENDM { a } else { d };
    let (zeroing, mut mxcsr) = (evex_zeroing(op.evex), mxcsr_evex(cpu, op.evex));
    let mut value = [0; 4];
    for index in 0..count {
        let lane = if active >> index & 1 != 0 {
            lane::<T, OP>([&a, &b, &d], index, count, op.immediate, &mut mxcsr)
        } else if zeroing {
            continue;
        } else {
            get(&old, index)
        };
        put(&mut value, index, lane);
    }
    commit_mxcsr_evex(engine, mxcsr, op.evex)?;
    set_zmm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn scalar<D, T: Wide, const OP: u8, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let active = evex_mask_bits(&engine.cpu, op.evex) & 1 != 0;
    let b = if !MEM {
        zmm(&engine.cpu, op.third)
    } else if active {
        let address = engine.linear(op);
        evex_load_masked(engine, address, bytes::<T>(), 1, 1)?
    } else {
        [0; 4]
    };
    let cpu = &engine.cpu;
    let (a, d) = (zmm(cpu, op.second), zmm(cpu, op.first));
    let mut mxcsr = mxcsr_evex(cpu, op.evex);
    let lane = if active {
        lane::<T, OP>([&a, &b, &d], 0, 1, op.immediate, &mut mxcsr)
    } else if evex_zeroing(op.evex) {
        T::cast(0)
    } else {
        get(&d, 0)
    };
    commit_mxcsr_evex(engine, mxcsr, op.evex)?;
    let upper = match OP {
        FMA => d[0],
        MOV if MEM => 0,
        _ => a[0],
    };
    let mut value = [upper, 0, 0, 0];
    put(&mut value, 0, lane);
    set_zmm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn compare<D, T: Wide, const CLASS: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = usize::from(op.extra);
    let active = evex_mask_bits(&engine.cpu, op.evex) & evex_full(count);
    let b = source::<D, T, CMP, MEM>(engine, op, count, active)?;
    let a = zmm(&engine.cpu, op.second);
    let (imm8, mut mxcsr) = (op.immediate as u8, mxcsr_evex(&engine.cpu, op.evex));
    let mut bits = 0;
    for index in (0..count).filter(|index| active >> index & 1 != 0) {
        let hit = if CLASS {
            get::<T>(&b, index).fpclass(imm8, mxcsr)
        } else {
            get::<T>(&a, index)
                .compare(get(&b, index), imm8, &mut mxcsr)
                .raw()
                != 0
        };
        bits |= u64::from(hit) << index;
    }
    commit_mxcsr_evex(engine, mxcsr, op.evex)?;
    engine.cpu.k[(op.first & 7) as usize] = bits;
    Ok(())
}

pub(crate) fn comi<D, T: Wide, const ORDERED: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let b = if MEM {
        let address = engine.linear(op);
        T::load(engine, address)?
    } else {
        get(&zmm(&engine.cpu, op.third), 0)
    };
    let a = get::<T>(&zmm(&engine.cpu, op.first), 0);
    let mut mxcsr = mxcsr_evex(&engine.cpu, op.evex);
    let flags = a.comi(b, ORDERED, &mut mxcsr);
    commit_mxcsr_evex(engine, mxcsr, op.evex)?;
    engine.cpu.flags = LazyFlags::from_eflags(flags);
    Ok(())
}
