pub(crate) mod arithmetic;
pub(crate) mod control;
pub(crate) mod mmx;
pub(crate) mod state;
pub(crate) mod transcendental;
pub(crate) mod transfer;

use crate::arch::f80::{CC_C1, EXC_DENORMAL, EXC_INVALID, EXC_STACK, EXC_ZERO_DIV, F80};
use crate::arch::register::SEGMENT_CS;
use crate::arch::x87::X87;
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::Outcome;

pub(crate) const REG: u8 = 0;
pub(crate) const M32: u8 = 1;
pub(crate) const M64: u8 = 2;
pub(crate) const M80: u8 = 3;
pub(crate) const I16: u8 = 4;
pub(crate) const I32: u8 = 5;
pub(crate) const I64: u8 = 6;
pub(crate) const BCD: u8 = 7;
pub(crate) const ZERO: u8 = 8;

const MATH_FAULT: u8 = 16;
const ERROR_SUMMARY: u16 = 0x0080;
const STACK_FAULT: u16 = EXC_INVALID | EXC_STACK;
const FAULTS: u16 = EXC_INVALID | EXC_DENORMAL | EXC_ZERO_DIV;

fn pending<D>(engine: &mut Engine<D>) -> Outcome {
    if engine.cpu.x87.status & ERROR_SUMMARY != 0 {
        return Err(engine.interrupt(MATH_FAULT));
    }
    Ok(())
}

fn prefix(byte: u8, long: bool) -> bool {
    matches!(
        byte,
        0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0x9B | 0xF0 | 0xF2 | 0xF3
    ) || (long && byte & 0xF0 == 0x40)
}

pub(crate) fn begin<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let mut raw = [0u8; 16];
    let length = (op.next.wrapping_sub(op.ip) as usize).min(15);
    engine.memory.copy_out(op.ip, &mut raw[..length]);
    let long = engine.cpu.bits == 64;
    let at = raw[..length]
        .iter()
        .position(|&byte| !prefix(byte, long))
        .unwrap_or(0);
    let opcode = u16::from(raw[at] & 7) << 8 | u16::from(raw[at + 1]);
    let cs = engine.cpu.segments[SEGMENT_CS].selector;
    let data = (M32..=BCD).contains(&op.third).then(|| {
        let segment = engine.cpu.segments.get(usize::from(op.memory.segment));
        (
            engine.effective(op),
            segment.map_or(0, |segment| segment.selector),
        )
    });
    engine.cpu.x87.record_op(op.ip, cs, data, opcode);
    Ok(())
}

fn fetch(x87: &X87, index: usize) -> (F80, u16) {
    if x87.is_empty(index) {
        (F80::IND, STACK_FAULT)
    } else {
        (x87.st(index), 0)
    }
}

fn operand<D>(engine: &mut Engine<D>, op: &Op<D>) -> Result<(F80, u16), Trap> {
    match op.third {
        REG => return Ok(fetch(&engine.cpu.x87, op.second.into())),
        ZERO => return Ok((F80::ZERO, 0)),
        _ => {}
    }
    let address = engine.linear(op);
    Ok(match op.third {
        M32 => F80::from_f32(u32::from_le_bytes(engine.read(address)?)),
        M64 => F80::from_f64(u64::from_le_bytes(engine.read(address)?)),
        M80 => (F80::from_bytes(engine.read(address)?), 0),
        I16 => (
            F80::from_i64(i16::from_le_bytes(engine.read(address)?).into()),
            0,
        ),
        I32 => (
            F80::from_i64(i32::from_le_bytes(engine.read(address)?).into()),
            0,
        ),
        I64 => (F80::from_i64(i64::from_le_bytes(engine.read(address)?)), 0),
        _ => (F80::from_bcd(engine.read(address)?), 0),
    })
}

fn accept(x87: &mut X87, flags: u16) -> bool {
    let fault = flags & !x87.control & FAULTS != 0;
    let flags = if fault {
        flags & (FAULTS | EXC_STACK)
    } else {
        flags
    };
    x87.raise(flags);
    x87.set_cc(CC_C1, flags);
    !fault
}

fn pop(x87: &mut X87, count: u8) {
    for _ in 0..count {
        x87.pop();
    }
}

fn settle(x87: &mut X87, index: usize, value: F80, flags: u16, pops: u8) {
    if accept(x87, flags) {
        x87.set_st(index, value);
        pop(x87, pops);
    }
}

fn overflow(x87: &mut X87) -> bool {
    if x87.is_empty(7) {
        return false;
    }
    if x87.control & EXC_INVALID != 0 {
        x87.set_st(0, F80::IND);
    }
    x87.push(F80::IND);
    true
}
