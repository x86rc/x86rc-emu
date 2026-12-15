use super::{source, Element};
use crate::arch::cpu::{RAX, RCX, RDX};
use crate::arch::flags::{mask, LazyFlags, CARRY, OVERFLOW, SIGN, ZERO};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::Outcome;
use crate::interpret::simd::{require_avx, set_xmm, xmm};

pub(crate) fn compare<
    D,
    const EXPLICIT: bool,
    const INDEX: bool,
    const VEX: bool,
    const MEM: bool,
>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let [b, _] = source::<D, false, MEM>(engine, op, false)?;
    let cpu = &mut engine.cpu;
    let a = xmm(cpu, op.second);
    let control = op.immediate as u8;
    let size: u32 = if control & 1 != 0 { 8 } else { 16 };
    let value = |v: u128, i: u32| match control & 3 {
        0 => i32::from(u8::load(v, i)),
        1 => i32::from(u16::load(v, i)),
        2 => i32::from(i8::load(v, i)),
        _ => i32::from(i16::load(v, i)),
    };
    let length = |v: u128, register: u8| {
        if !EXPLICIT {
            return (0..size).find(|&i| value(v, i) == 0).unwrap_or(size);
        }
        let raw = cpu.regs[usize::from(register)];
        let length = if op.extra != 0 {
            (raw as i64).unsigned_abs()
        } else {
            (raw as i32).unsigned_abs().into()
        };
        length.min(size.into()) as u32
    };
    let (left, right) = (length(a, RAX), length(b, RDX));
    let equal = |i: u32, j: u32| value(a, i) == value(b, j);
    let matched = |j: u32| match (control >> 2) & 3 {
        0 => j < right && (0..left).any(|i| equal(i, j)),
        1 => {
            j < right
                && (0..left / 2)
                    .any(|k| value(a, 2 * k) <= value(b, j) && value(b, j) <= value(a, 2 * k + 1))
        }
        2 => (j >= left && j >= right) || (j < left && j < right && equal(j, j)),
        _ => (0..size - j).all(|k| k >= left || (j + k < right && equal(k, j + k))),
    };
    let first = (0..size).fold(0u32, |bits, j| bits | u32::from(matched(j)) << j);
    let result = match (control >> 4) & 3 {
        1 => first ^ ((1 << size) - 1),
        3 => first ^ ((1 << right) - 1),
        _ => first,
    };
    if INDEX {
        let index = match result {
            0 => size,
            _ if control & 0x40 != 0 => 31 - result.leading_zeros(),
            _ => result.trailing_zeros(),
        };
        cpu.regs[usize::from(RCX)] = index.into();
    } else {
        let bits = 128 / size;
        let output = if control & 0x40 != 0 {
            (0..size)
                .filter(|i| (result >> i) & 1 != 0)
                .fold(0, |output, i| output | u128::from(mask(bits)) << (i * bits))
        } else {
            result.into()
        };
        set_xmm::<VEX>(cpu, 0, output);
    }
    cpu.flags = LazyFlags::from_eflags(
        (u64::from(result != 0) * CARRY)
            | (u64::from(right < size) * ZERO)
            | (u64::from(left < size) * SIGN)
            | (u64::from(result & 1) * OVERFLOW),
    );
    Ok(())
}
