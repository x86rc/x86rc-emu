use iced_x86::Mnemonic;

use super::pending;
use crate::arch::float::{f32_to_i32, f64_to_i32, i32_to_f32, i32_to_f64};
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width, W32};
use crate::interpret::simd::{
    commit_mxcsr, mxcsr_scratch, read_m128, read_m16, read_m32, read_m64, set_xmm, write_m32,
    write_m64, xmm,
};

pub(crate) const MM: u8 = 0;
pub(crate) const M16: u8 = 1;
pub(crate) const M32: u8 = 2;
pub(crate) const M64: u8 = 3;
pub(crate) const M128: u8 = 4;
pub(crate) const IMM: u8 = 5;
pub(crate) const R32: u8 = 6;
pub(crate) const R64: u8 = 7;
pub(crate) const XMM: u8 = 8;

const LOW: u128 = u64::MAX as u128;

fn source<D, const PLACE: u8>(engine: &mut Engine<D>, op: &Op<D>) -> Result<u64, Trap> {
    let cpu = &engine.cpu;
    Ok(match PLACE {
        MM => cpu.x87.mm(op.second.into()),
        M16 => read_m16(engine, op)?.into(),
        M32 => read_m32(engine, op)?.into(),
        M64 => read_m64(engine, op)?,
        IMM => op.immediate,
        R32 => W32::register(cpu, op.second),
        R64 => cpu.regs[usize::from(op.second & 31)],
        _ => xmm(cpu, op.second) as u64,
    })
}

pub(crate) fn load<D, const PLACE: u8>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let value = source::<D, PLACE>(engine, op)?;
    engine.cpu.x87.set_mm(op.first.into(), value);
    Ok(())
}

pub(crate) fn store<D, const PLACE: u8>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let cpu = &mut engine.cpu;
    let value = cpu.x87.mm(op.second.into());
    match PLACE {
        M32 => write_m32(engine, op, value as u32)?,
        M64 => write_m64(engine, op, value)?,
        R32 => W32::set_register(cpu, op.first, value),
        R64 => cpu.regs[usize::from(op.first & 31)] = value,
        _ => set_xmm::<false>(cpu, op.first, value.into()),
    }
    engine.cpu.x87.enter_mmx();
    Ok(())
}

pub(crate) fn binary<D, const PLACE: u8>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let right = source::<D, PLACE>(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let value = compute(
        op.code.mnemonic(),
        x87.mm(op.first.into()),
        right,
        op.immediate,
    );
    x87.set_mm(op.first.into(), value);
    Ok(())
}

pub(crate) fn insert<D, const PLACE: u8>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let word = source::<D, PLACE>(engine, op)? & 0xFFFF;
    let shift = (op.immediate & 3) * 16;
    let x87 = &mut engine.cpu.x87;
    let value = (x87.mm(op.first.into()) & !(0xFFFF << shift)) | word << shift;
    x87.set_mm(op.first.into(), value);
    Ok(())
}

pub(crate) fn extract<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let cpu = &mut engine.cpu;
    cpu.x87.enter_mmx();
    let word = (cpu.x87.mm(op.second.into()) >> ((op.immediate & 3) * 16)) & 0xFFFF;
    cpu.regs[usize::from(op.first & 31)] = word;
    Ok(())
}

pub(crate) fn move_mask<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let cpu = &mut engine.cpu;
    cpu.x87.enter_mmx();
    let value = cpu.x87.mm(op.second.into());
    cpu.regs[usize::from(op.first & 31)] =
        (0..8).fold(0, |mask, i| mask | ((value >> (8 * i + 7)) & 1) << i);
    Ok(())
}

pub(crate) fn masked_store<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let x87 = &engine.cpu.x87;
    let (value, mask) = (x87.mm(op.first.into()), x87.mm(op.second.into()));
    let address = engine.linear(op);
    engine.check_access(address, 8, true)?;
    for i in (0..8).filter(|i| (mask >> (8 * i + 7)) & 1 != 0) {
        let byte = (value >> (8 * i)) as u8;
        engine.write(
            address.wrapping_add(i) & engine.cpu.linear_mask,
            [byte],
            byte.into(),
        )?;
    }
    engine.cpu.x87.enter_mmx();
    Ok(())
}

pub(crate) fn emms<D>(engine: &mut Engine<D>, _: &Op<D>) -> Outcome {
    pending(engine)?;
    engine.cpu.x87.emms();
    Ok(())
}

pub(crate) fn to_float<D, const MEMORY: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let value = if MEMORY {
        read_m64(engine, op)?
    } else {
        pending(engine)?;
        engine.cpu.x87.mm(op.second.into())
    };
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let (low, high) = (value as i32, (value >> 32) as i32);
    let result = if op.code.mnemonic() == Mnemonic::Cvtpi2pd {
        u128::from(i32_to_f64(low, &mut mxcsr)) | u128::from(i32_to_f64(high, &mut mxcsr)) << 64
    } else {
        let packed =
            u64::from(i32_to_f32(low, &mut mxcsr)) | u64::from(i32_to_f32(high, &mut mxcsr)) << 32;
        (xmm(&engine.cpu, op.first) & !LOW) | u128::from(packed)
    };
    commit_mxcsr(engine, mxcsr)?;
    if !MEMORY {
        engine.cpu.x87.enter_mmx();
    }
    set_xmm::<false>(&mut engine.cpu, op.first, result);
    Ok(())
}

pub(crate) fn to_integer<D, const MEMORY: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let mnemonic = op.code.mnemonic();
    let double = matches!(mnemonic, Mnemonic::Cvtpd2pi | Mnemonic::Cvttpd2pi);
    let value = match (MEMORY, double) {
        (true, true) => read_m128::<D, true>(engine, op)?,
        (true, false) => read_m64(engine, op)?.into(),
        _ => xmm(&engine.cpu, op.second),
    };
    let truncate = matches!(mnemonic, Mnemonic::Cvttps2pi | Mnemonic::Cvttpd2pi);
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let [low, high] = if double {
        [value as u64, (value >> 64) as u64].map(|lane| f64_to_i32(lane, truncate, &mut mxcsr))
    } else {
        [value as u32, (value >> 32) as u32].map(|lane| f32_to_i32(lane, truncate, &mut mxcsr))
    };
    commit_mxcsr(engine, mxcsr)?;
    engine.cpu.x87.set_mm(
        op.first.into(),
        u64::from(low as u32) | u64::from(high as u32) << 32,
    );
    Ok(())
}

fn lanes<const BITS: u32>(a: u64, b: u64, f: impl Fn(u64, u64) -> u64) -> u64 {
    let mask = u64::MAX >> (64 - BITS);
    (0..64).step_by(BITS as usize).fold(0, |value, shift| {
        value | (f((a >> shift) & mask, (b >> shift) & mask) & mask) << shift
    })
}

fn signed<const BITS: u32>(value: u64) -> i64 {
    ((value << (64 - BITS)) as i64) >> (64 - BITS)
}

fn saturate<const BITS: u32>(value: i64) -> u64 {
    let max = (1i64 << (BITS - 1)) - 1;
    value.clamp(-max - 1, max) as u64
}

fn saturate_unsigned<const BITS: u32>(value: i64) -> u64 {
    value.clamp(0, (1 << BITS) - 1) as u64
}

fn fill(condition: bool) -> u64 {
    if condition {
        u64::MAX
    } else {
        0
    }
}

fn horizontal<const BITS: u32>(a: u64, b: u64, f: impl Fn(u64, u64) -> u64) -> u64 {
    let mask = u64::MAX >> (64 - BITS);
    let count = 64 / BITS;
    (0..count).fold(0, |value, i| {
        let source = if i < count / 2 { a } else { b };
        let shift = (2 * i % count) * BITS;
        let pair = f((source >> shift) & mask, (source >> (shift + BITS)) & mask);
        value | (pair & mask) << (i * BITS)
    })
}

fn pack<const BITS: u32>(a: u64, b: u64, f: impl Fn(i64) -> u64) -> u64 {
    let count = 64 / BITS;
    let half = BITS / 2;
    let mask = u64::MAX >> (64 - half);
    (0..2 * count).fold(0, |value, i| {
        let source = if i < count { a } else { b };
        value | (f(signed::<BITS>(source >> (i % count * BITS))) & mask) << (i * half)
    })
}

fn unpack<const BITS: u32>(a: u64, b: u64, high: bool) -> u64 {
    let mask = u64::MAX >> (64 - BITS);
    let base = if high { 32 } else { 0 };
    (0..32 / BITS).fold(0, |value, i| {
        let shift = base + i * BITS;
        value
            | ((a >> shift) & mask) << (2 * i * BITS)
            | ((b >> shift) & mask) << ((2 * i + 1) * BITS)
    })
}

fn sign<const BITS: u32>(a: u64, b: u64) -> u64 {
    lanes::<BITS>(a, b, |x, y| match signed::<BITS>(y).signum() {
        -1 => x.wrapping_neg(),
        0 => 0,
        _ => x,
    })
}

fn compute(mnemonic: Mnemonic, a: u64, b: u64, imm: u64) -> u64 {
    match mnemonic {
        Mnemonic::Paddb => lanes::<8>(a, b, u64::wrapping_add),
        Mnemonic::Paddw => lanes::<16>(a, b, u64::wrapping_add),
        Mnemonic::Paddd => lanes::<32>(a, b, u64::wrapping_add),
        Mnemonic::Paddq => a.wrapping_add(b),
        Mnemonic::Psubb => lanes::<8>(a, b, u64::wrapping_sub),
        Mnemonic::Psubw => lanes::<16>(a, b, u64::wrapping_sub),
        Mnemonic::Psubd => lanes::<32>(a, b, u64::wrapping_sub),
        Mnemonic::Psubq => a.wrapping_sub(b),
        Mnemonic::Paddsb => lanes::<8>(a, b, |x, y| saturate::<8>(signed::<8>(x) + signed::<8>(y))),
        Mnemonic::Paddsw => lanes::<16>(a, b, |x, y| {
            saturate::<16>(signed::<16>(x) + signed::<16>(y))
        }),
        Mnemonic::Psubsb => lanes::<8>(a, b, |x, y| saturate::<8>(signed::<8>(x) - signed::<8>(y))),
        Mnemonic::Psubsw => lanes::<16>(a, b, |x, y| {
            saturate::<16>(signed::<16>(x) - signed::<16>(y))
        }),
        Mnemonic::Paddusb => lanes::<8>(a, b, |x, y| (x + y).min(0xFF)),
        Mnemonic::Paddusw => lanes::<16>(a, b, |x, y| (x + y).min(0xFFFF)),
        Mnemonic::Psubusb => lanes::<8>(a, b, u64::saturating_sub),
        Mnemonic::Psubusw => lanes::<16>(a, b, u64::saturating_sub),
        Mnemonic::Pmullw => lanes::<16>(a, b, |x, y| x * y),
        Mnemonic::Pmulhw => lanes::<16>(a, b, |x, y| {
            ((signed::<16>(x) * signed::<16>(y)) >> 16) as u64
        }),
        Mnemonic::Pmulhuw => lanes::<16>(a, b, |x, y| (x * y) >> 16),
        Mnemonic::Pmulhrsw => lanes::<16>(a, b, |x, y| {
            ((((signed::<16>(x) * signed::<16>(y)) >> 14) + 1) >> 1) as u64
        }),
        Mnemonic::Pmuludq => (a & 0xFFFF_FFFF) * (b & 0xFFFF_FFFF),
        Mnemonic::Pmaddwd => lanes::<32>(a, b, |x, y| {
            (signed::<16>(x) * signed::<16>(y) + signed::<16>(x >> 16) * signed::<16>(y >> 16))
                as u64
        }),
        Mnemonic::Pmaddubsw => lanes::<16>(a, b, |x, y| {
            saturate::<16>(
                (x & 0xFF) as i64 * signed::<8>(y) + (x >> 8) as i64 * signed::<8>(y >> 8),
            )
        }),
        Mnemonic::Pcmpeqb => lanes::<8>(a, b, |x, y| fill(x == y)),
        Mnemonic::Pcmpeqw => lanes::<16>(a, b, |x, y| fill(x == y)),
        Mnemonic::Pcmpeqd => lanes::<32>(a, b, |x, y| fill(x == y)),
        Mnemonic::Pcmpgtb => lanes::<8>(a, b, |x, y| fill(signed::<8>(x) > signed::<8>(y))),
        Mnemonic::Pcmpgtw => lanes::<16>(a, b, |x, y| fill(signed::<16>(x) > signed::<16>(y))),
        Mnemonic::Pcmpgtd => lanes::<32>(a, b, |x, y| fill(signed::<32>(x) > signed::<32>(y))),
        Mnemonic::Pand => a & b,
        Mnemonic::Pandn => !a & b,
        Mnemonic::Por => a | b,
        Mnemonic::Pxor => a ^ b,
        Mnemonic::Psllw => fill(b < 16) & lanes::<16>(a, 0, |x, _| x << (b & 15)),
        Mnemonic::Pslld => fill(b < 32) & lanes::<32>(a, 0, |x, _| x << (b & 31)),
        Mnemonic::Psllq => fill(b < 64) & (a << (b & 63)),
        Mnemonic::Psrlw => fill(b < 16) & lanes::<16>(a, 0, |x, _| x >> (b & 15)),
        Mnemonic::Psrld => fill(b < 32) & lanes::<32>(a, 0, |x, _| x >> (b & 31)),
        Mnemonic::Psrlq => fill(b < 64) & (a >> (b & 63)),
        Mnemonic::Psraw => lanes::<16>(a, 0, |x, _| (signed::<16>(x) >> b.min(15)) as u64),
        Mnemonic::Psrad => lanes::<32>(a, 0, |x, _| (signed::<32>(x) >> b.min(31)) as u64),
        Mnemonic::Pavgb => lanes::<8>(a, b, |x, y| (x + y + 1) >> 1),
        Mnemonic::Pavgw => lanes::<16>(a, b, |x, y| (x + y + 1) >> 1),
        Mnemonic::Pmaxsw => lanes::<16>(a, b, |x, y| {
            if signed::<16>(x) > signed::<16>(y) {
                x
            } else {
                y
            }
        }),
        Mnemonic::Pminsw => lanes::<16>(a, b, |x, y| {
            if signed::<16>(x) < signed::<16>(y) {
                x
            } else {
                y
            }
        }),
        Mnemonic::Pmaxub => lanes::<8>(a, b, u64::max),
        Mnemonic::Pminub => lanes::<8>(a, b, u64::min),
        Mnemonic::Psadbw => (0..64)
            .step_by(8)
            .map(|shift| ((a >> shift) & 0xFF).abs_diff((b >> shift) & 0xFF))
            .sum(),
        Mnemonic::Pabsb => lanes::<8>(b, 0, |x, _| signed::<8>(x).unsigned_abs()),
        Mnemonic::Pabsw => lanes::<16>(b, 0, |x, _| signed::<16>(x).unsigned_abs()),
        Mnemonic::Pabsd => lanes::<32>(b, 0, |x, _| signed::<32>(x).unsigned_abs()),
        Mnemonic::Psignb => sign::<8>(a, b),
        Mnemonic::Psignw => sign::<16>(a, b),
        Mnemonic::Psignd => sign::<32>(a, b),
        Mnemonic::Pshufb => lanes::<8>(b, 0, |control, _| {
            fill(control & 0x80 == 0) & (a >> (8 * (control & 7))) & 0xFF
        }),
        Mnemonic::Phaddw => horizontal::<16>(a, b, u64::wrapping_add),
        Mnemonic::Phaddd => horizontal::<32>(a, b, u64::wrapping_add),
        Mnemonic::Phaddsw => horizontal::<16>(a, b, |x, y| {
            saturate::<16>(signed::<16>(x) + signed::<16>(y))
        }),
        Mnemonic::Phsubw => horizontal::<16>(a, b, u64::wrapping_sub),
        Mnemonic::Phsubd => horizontal::<32>(a, b, u64::wrapping_sub),
        Mnemonic::Phsubsw => horizontal::<16>(a, b, |x, y| {
            saturate::<16>(signed::<16>(x) - signed::<16>(y))
        }),
        Mnemonic::Packsswb => pack::<16>(a, b, saturate::<8>),
        Mnemonic::Packssdw => pack::<32>(a, b, saturate::<16>),
        Mnemonic::Packuswb => pack::<16>(a, b, saturate_unsigned::<8>),
        Mnemonic::Punpcklbw => unpack::<8>(a, b, false),
        Mnemonic::Punpcklwd => unpack::<16>(a, b, false),
        Mnemonic::Punpckldq => unpack::<32>(a, b, false),
        Mnemonic::Punpckhbw => unpack::<8>(a, b, true),
        Mnemonic::Punpckhwd => unpack::<16>(a, b, true),
        Mnemonic::Punpckhdq => unpack::<32>(a, b, true),
        Mnemonic::Palignr => match imm {
            0..=15 => ((u128::from(a) << 64 | u128::from(b)) >> (8 * imm)) as u64,
            _ => 0,
        },
        Mnemonic::Pshufw => (0..4).fold(0, |value, i| {
            value | ((b >> (16 * ((imm >> (2 * i)) & 3))) & 0xFFFF) << (16 * i)
        }),
        _ => unreachable!(),
    }
}
