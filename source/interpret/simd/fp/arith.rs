use crate::arch::flags::{LazyFlags, CARRY, ZERO};
use crate::arch::float::{rcp_f32, rsqrt_f32};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::Outcome;
use crate::interpret::simd::fp::{assemble, get, map, merge, source, vector, Real};
use crate::interpret::simd::{
    binary_128_256, commit_mxcsr, mxcsr_scratch, require_avx, set_xmm, set_ymm, xmm, ymm,
};

pub(crate) const ADD: u8 = 0;
pub(crate) const SUB: u8 = 1;
pub(crate) const MUL: u8 = 2;
pub(crate) const DIV: u8 = 3;
pub(crate) const MIN: u8 = 4;
pub(crate) const MAX: u8 = 5;
pub(crate) const SQRT: u8 = 6;
pub(crate) const RCP: u8 = 7;
pub(crate) const RSQRT: u8 = 8;
pub(crate) const ROUND: u8 = 9;
pub(crate) const CMP: u8 = 10;
pub(crate) const MOV: u8 = 11;
pub(crate) const AND: u8 = 12;
pub(crate) const ANDN: u8 = 13;
pub(crate) const OR: u8 = 14;
pub(crate) const XOR: u8 = 15;
pub(crate) const HADD: u8 = 16;
pub(crate) const HSUB: u8 = 17;
pub(crate) const ADDSUB: u8 = 18;
pub(crate) const UNPCKL: u8 = 19;
pub(crate) const UNPCKH: u8 = 20;
pub(crate) const SHUF: u8 = 21;
pub(crate) const PERMIL: u8 = 22;
pub(crate) const PERMILV: u8 = 23;
pub(crate) const BLEND: u8 = 24;
pub(crate) const BLENDV: u8 = 25;
pub(crate) const MOVLH: u8 = 27;
pub(crate) const MOVHL: u8 = 28;
pub(crate) const EVEN: u8 = 29;
pub(crate) const ODD: u8 = 30;
pub(crate) const CVTDQ: u8 = 31;
pub(crate) const CVT: u8 = 32;
pub(crate) const CVTT: u8 = 33;

pub(crate) const MADD: u8 = 0;
pub(crate) const MSUB: u8 = 1;
pub(crate) const NMADD: u8 = 2;
pub(crate) const NMSUB: u8 = 3;
pub(crate) const MADDSUB: u8 = 4;
pub(crate) const MSUBADD: u8 = 5;

fn arith<T: Real, const K: u8>(a: T, b: T, imm8: u8, mxcsr: &mut u32) -> T {
    match K {
        ADD => a.add(b, mxcsr),
        SUB => a.sub(b, mxcsr),
        MUL => a.mul(b, mxcsr),
        DIV => a.div(b, mxcsr),
        MIN => a.minimum(b, mxcsr),
        MAX => a.maximum(b, mxcsr),
        SQRT => b.sqrt(mxcsr),
        RCP => T::cast(rcp_f32(b.raw() as u32).into()),
        RSQRT => T::cast(rsqrt_f32(b.raw() as u32).into()),
        ROUND => b.round(imm8, mxcsr),
        CMP => a.compare(b, imm8, mxcsr),
        _ => b,
    }
}

fn lane<T: Real, const K: u8>(
    a: u128,
    b: u128,
    mask: u128,
    half: u32,
    imm8: u8,
    mxcsr: &mut u32,
) -> u128 {
    let count = 128 / T::BITS;
    let x = |index: u32| T::lane(a, index);
    let y = |index: u32| T::lane(b, index);
    let select = u32::from(if count == 2 { imm8 >> (2 * half) } else { imm8 });
    let pick = |index: u32| select >> (index * count / 2) & (count - 1);
    match K {
        AND => a & b,
        ANDN => !a & b,
        OR => a | b,
        XOR => a ^ b,
        MOV => b,
        HADD | HSUB => map(|index| {
            let (from, pair) = if index < count / 2 {
                (a, 2 * index)
            } else {
                (b, 2 * index - count)
            };
            let (p, q) = (T::lane(from, pair), T::lane(from, pair + 1));
            if K == HADD {
                p.add(q, mxcsr)
            } else {
                p.sub(q, mxcsr)
            }
        }),
        ADDSUB => map(|index| {
            if index % 2 == 0 {
                x(index).sub(y(index), mxcsr)
            } else {
                x(index).add(y(index), mxcsr)
            }
        }),
        UNPCKL => map(|index| {
            if index % 2 == 0 {
                x(index / 2)
            } else {
                y(index / 2)
            }
        }),
        UNPCKH => map(|index| {
            let from = (count + index) / 2;
            if index % 2 == 0 {
                x(from)
            } else {
                y(from)
            }
        }),
        SHUF => map(|index| {
            if index < count / 2 {
                x(pick(index))
            } else {
                y(pick(index))
            }
        }),
        PERMIL => map(|index| y(pick(index))),
        PERMILV => map(|index| {
            let control = y(index).raw() as u32 >> u32::from(count == 2);
            x(control & (count - 1))
        }),
        BLEND => map(|index| {
            if imm8 >> (half * count + index) & 1 != 0 {
                y(index)
            } else {
                x(index)
            }
        }),
        BLENDV => map(|index| {
            if T::lane(mask, index).sign() {
                y(index)
            } else {
                x(index)
            }
        }),
        MOVLH => u128::from(a as u64) | b << 64,
        MOVHL => b >> 64 | a >> 64 << 64,
        EVEN => map(|index| y(index & !1)),
        ODD => map(|index| y(index | 1)),
        CVTDQ => map(|index| T::from_int(i64::from(y(index).raw() as i32), mxcsr)),
        CVT | CVTT => map(|index| T::cast(y(index).to_int(false, K == CVTT, mxcsr).into())),
        _ => map(|index| arith::<T, K>(x(index), y(index), imm8, mxcsr)),
    }
}

pub(crate) fn packed<
    D,
    T: Real,
    const K: u8,
    const VEX: bool,
    const WIDE: bool,
    const MEM: bool,
    const ALIGNED: bool,
>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    let imm8 = op.immediate as u8;
    let mask = ymm(&engine.cpu, op.extra);
    let mut half = 0;
    binary_128_256::<D, VEX, WIDE, MEM, ALIGNED>(engine, op, |a, b, mxcsr| {
        let value = lane::<T, K>(a, b, mask[half], half as u32, imm8, mxcsr);
        half += 1;
        value
    })
}

pub(crate) fn scalar<D, T: Real, const K: u8, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let b = source::<D, T, MEM>(engine, op)?;
    let a = xmm(&engine.cpu, op.second);
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let value = arith::<T, K>(T::lane(a, 0), b, op.immediate as u8, &mut mxcsr);
    commit_mxcsr(engine, mxcsr)?;
    set_xmm::<VEX>(&mut engine.cpu, op.first, merge(a, value));
    Ok(())
}

pub(crate) fn dot<
    D,
    T: Real,
    const VEX: bool,
    const WIDE: bool,
    const MEM: bool,
    const ALIGNED: bool,
>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let b = vector::<D, WIDE, MEM, ALIGNED>(engine, op)?;
    let a = ymm(&engine.cpu, op.second);
    let imm8 = op.immediate as u8;
    let (halves, mut width) = (if WIDE { 2 } else { 1 }, 128 / T::BITS);
    let mut terms = [[T::cast(0); 4]; 2];
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    for (half, terms) in terms[..halves].iter_mut().enumerate() {
        for (index, term) in (0..width).zip(terms.iter_mut()) {
            if imm8 >> (4 + index) & 1 != 0 {
                *term = T::lane(a[half], index).mul(T::lane(b[half], index), &mut mxcsr);
            }
        }
    }
    commit_mxcsr(engine, mxcsr)?;
    while width > 1 {
        width /= 2;
        let mut mxcsr = mxcsr_scratch(&engine.cpu);
        for terms in &mut terms[..halves] {
            for index in 0..width as usize {
                terms[index] = terms[2 * index].add(terms[2 * index + 1], &mut mxcsr);
            }
        }
        commit_mxcsr(engine, mxcsr)?;
    }
    let value = terms.map(|terms| {
        map(|index| {
            if imm8 >> index & 1 != 0 {
                terms[0]
            } else {
                T::cast(0)
            }
        })
    });
    if WIDE {
        set_ymm(&mut engine.cpu, op.first, value);
    } else {
        set_xmm::<VEX>(&mut engine.cpu, op.first, value[0]);
    }
    Ok(())
}

pub(crate) fn fma<D, T: Real, const SCALAR: bool, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let x2 = if SCALAR {
        [source::<D, T, MEM>(engine, op)?.raw(), 0]
    } else {
        vector::<D, WIDE, MEM, false>(engine, op)?
    };
    let x0 = ymm(&engine.cpu, op.first);
    let x1 = ymm(&engine.cpu, op.second);
    let (a, b, c) = match op.extra >> 4 {
        0 => (x0, x2, x1),
        1 => (x1, x0, x2),
        _ => (x1, x2, x0),
    };
    let kind = op.extra & 15;
    let count = if SCALAR {
        1
    } else if WIDE {
        256 / T::BITS
    } else {
        128 / T::BITS
    };
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let mut value = assemble::<T>(count, |index| {
        let neg_c = if kind < MADDSUB {
            kind & 1 != 0
        } else {
            (index % 2 == 0) == (kind == MADDSUB)
        };
        get::<T>(a, index).fma(
            get(b, index),
            get(c, index),
            kind & 2 != 0,
            neg_c,
            &mut mxcsr,
        )
    });
    if SCALAR {
        value[0] = merge(x0[0], T::lane(value[0], 0));
    }
    commit_mxcsr(engine, mxcsr)?;
    set_ymm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn comi<D, T: Real, const ORDERED: bool, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let b = source::<D, T, MEM>(engine, op)?;
    let a = T::lane(xmm(&engine.cpu, op.first), 0);
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let flags = a.comi(b, ORDERED, &mut mxcsr);
    commit_mxcsr(engine, mxcsr)?;
    engine.cpu.flags = LazyFlags::from_eflags(flags);
    Ok(())
}

pub(crate) fn test<D, T: Real, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let b = vector::<D, WIDE, MEM, false>(engine, op)?;
    let a = ymm(&engine.cpu, op.first);
    let count = if WIDE { 256 } else { 128 } / T::BITS;
    let clear = |value: [u128; 2]| (0..count).all(|index| !get::<T>(value, index).sign());
    let zero = clear([a[0] & b[0], a[1] & b[1]]);
    let carry = clear([!a[0] & b[0], !a[1] & b[1]]);
    engine.cpu.flags =
        LazyFlags::from_eflags((u64::from(zero) * ZERO) | (u64::from(carry) * CARRY));
    Ok(())
}
