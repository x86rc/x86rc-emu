pub(crate) mod access;
mod crypto;
pub(crate) mod lanes;
pub(crate) mod scalar;
pub(crate) mod string;

use crate::arch::cpu::Cpu;
use crate::arch::flags::{mask, LazyFlags, CARRY, ZERO};
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width};
use crate::interpret::simd::{
    read_m128, read_m16, read_m32, read_m64, read_m8, require_avx, set_xmm, set_ymm, src128,
    src256, xmm, ymm,
};

pub(crate) trait Lane {
    const HIGH: u32 = 0;
    const ALIGNED: Option<bool> = None;

    fn apply(a: u128, b: u128, imm: u8) -> u128;
}

pub(crate) trait Cross {
    fn apply(a: [u128; 2], b: [u128; 2], imm: u8) -> [u128; 2];
}

pub(crate) struct Immediate<T>(T);

impl<T: Lane> Lane for Immediate<T> {
    #[inline(always)]
    fn apply(_: u128, b: u128, imm: u8) -> u128 {
        T::apply(b, imm.into(), 0)
    }
}

pub(crate) trait Element: Copy {
    const BITS: u32;

    fn load(value: u128, index: u32) -> Self;
    fn store(self, index: u32) -> u128;
    fn widen(self) -> u64;
}

macro_rules! element {
    ($($lane:ty),*) => {$(
        impl Element for $lane {
            const BITS: u32 = <$lane>::BITS;

            #[inline(always)]
            fn load(value: u128, index: u32) -> Self {
                (value >> (index * Self::BITS)) as $lane
            }

            #[inline(always)]
            fn store(self, index: u32) -> u128 {
                (i128::from(self) as u128 & (u128::MAX >> (128 - Self::BITS))) << (index * Self::BITS)
            }

            #[inline(always)]
            fn widen(self) -> u64 {
                i128::from(self) as u64
            }
        }
    )*};
}

element!(u8, u16, u32, u64, i8, i16, i32, i64);

#[inline(always)]
pub(crate) fn build<T: Element>(f: impl Fn(u32) -> T) -> u128 {
    (0..128 / T::BITS).fold(0, |value, i| value | f(i).store(i))
}

#[inline(always)]
pub(crate) fn map<T: Element>(value: u128, f: impl Fn(T) -> T) -> u128 {
    build(|i| f(T::load(value, i)))
}

#[inline(always)]
pub(crate) fn zip<T: Element>(a: u128, b: u128, f: impl Fn(T, T) -> T) -> u128 {
    build(|i| f(T::load(a, i), T::load(b, i)))
}

#[inline(always)]
pub(crate) fn element(value: [u128; 2], bits: u32, index: u32) -> u64 {
    let bit = index * bits;
    (value[(bit / 128) as usize] >> (bit % 128)) as u64 & mask(bits)
}

#[inline(always)]
pub(crate) fn set_element(value: &mut [u128; 2], bits: u32, index: u32, element: u64) {
    let bit = index * bits;
    let shift = bit % 128;
    let field = u128::from(mask(bits)) << shift;
    let lane = &mut value[(bit / 128) as usize];
    *lane = (*lane & !field) | (u128::from(element) << shift & field);
}

#[inline(always)]
pub(crate) fn source<D, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
    aligned: bool,
) -> Result<[u128; 2], Trap> {
    Ok(match (WIDE, aligned) {
        (true, true) => src256::<D, MEM, true>(engine, op)?,
        (true, false) => src256::<D, MEM, false>(engine, op)?,
        (false, true) => [src128::<D, MEM, true>(engine, op)?, 0],
        (false, false) => [src128::<D, MEM, false>(engine, op)?, 0],
    })
}

#[inline(always)]
pub(crate) fn target<const VEX: bool, const WIDE: bool>(cpu: &mut Cpu, slot: u8, value: [u128; 2]) {
    if WIDE {
        set_ymm(cpu, slot, value);
    } else {
        set_xmm::<VEX>(cpu, slot, value[0]);
    }
}

#[inline(always)]
pub(crate) fn scalar<D, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
    bytes: u32,
) -> Result<u128, Trap> {
    if !MEM {
        return Ok(xmm(&engine.cpu, op.third));
    }
    Ok(match bytes {
        1 => read_m8(engine, op)?.into(),
        2 => read_m16(engine, op)?.into(),
        4 => read_m32(engine, op)?.into(),
        8 => read_m64(engine, op)?.into(),
        _ => read_m128::<D, false>(engine, op)?,
    })
}

#[inline(always)]
pub(crate) fn integer<D, W: Width, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Result<u64, Trap> {
    if MEM {
        let address = engine.linear(op);
        W::load(engine, address)
    } else {
        Ok(W::register(&engine.cpu, op.third))
    }
}

pub(crate) fn binary<D, T: Lane, const VEX: bool, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let b = source::<D, WIDE, MEM>(engine, op, T::ALIGNED.unwrap_or(!VEX))?;
    let a = ymm(&engine.cpu, op.second);
    let imm = op.immediate as u8;
    let high = if WIDE {
        T::apply(a[1], b[1], imm >> T::HIGH)
    } else {
        0
    };
    target::<VEX, WIDE>(&mut engine.cpu, op.first, [T::apply(a[0], b[0], imm), high]);
    Ok(())
}

pub(crate) fn shift<D, T: Lane, const VEX: bool, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let [count, _] = source::<D, false, MEM>(engine, op, !VEX)?;
    let value = ymm(&engine.cpu, op.second).map(|lane| T::apply(lane, count, 0));
    target::<VEX, WIDE>(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn blend<D, const VEX: bool, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let b = source::<D, WIDE, MEM>(engine, op, !VEX)?;
    let cpu = &mut engine.cpu;
    let (a, selector) = (ymm(cpu, op.second), ymm(cpu, op.extra));
    let pick = |i: usize| {
        let select = map(selector[i], |x: i8| x >> 7);
        (b[i] & select) | (a[i] & !select)
    };
    target::<VEX, WIDE>(cpu, op.first, [pick(0), pick(1)]);
    Ok(())
}

pub(crate) fn test<D, const VEX: bool, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let b = source::<D, WIDE, MEM>(engine, op, !VEX)?;
    let a = ymm(&engine.cpu, op.second);
    let zero = (a[0] & b[0]) | (a[1] & b[1]) == 0;
    let carry = (!a[0] & b[0]) | (!a[1] & b[1]) == 0;
    engine.cpu.flags =
        LazyFlags::from_eflags((u64::from(zero) * ZERO) | (u64::from(carry) * CARRY));
    Ok(())
}

pub(crate) fn cross<D, T: Cross, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let b = src256::<D, MEM, false>(engine, op)?;
    let a = ymm(&engine.cpu, op.second);
    set_ymm(
        &mut engine.cpu,
        op.first,
        T::apply(a, b, op.immediate as u8),
    );
    Ok(())
}

pub(crate) fn extend<
    D,
    S: Element,
    T: Element,
    const VEX: bool,
    const WIDE: bool,
    const MEM: bool,
>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let count = if WIDE { 256 } else { 128 } / T::BITS;
    let source = scalar::<D, MEM>(engine, op, count * S::BITS / 8)?;
    let mut value = [0; 2];
    for i in 0..count {
        set_element(&mut value, T::BITS, i, S::load(source, i).widen());
    }
    target::<VEX, WIDE>(&mut engine.cpu, op.first, value);
    Ok(())
}
