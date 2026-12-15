use iced_x86::Mnemonic;

use super::{accept, begin, fetch, operand, pending, pop, I16, I32, I64, M32, M64, M80, REG};
use crate::arch::f80::{
    const_l2e, const_l2t, const_lg2, const_ln2, const_pi, Rounding, CC_C1, EXC_DENORMAL,
    EXC_INVALID, EXC_OVERFLOW, EXC_UNDERFLOW, EXC_ZERO_DIV, F80,
};
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::Outcome;

const STORE_FAULTS: u16 = EXC_INVALID | EXC_DENORMAL | EXC_ZERO_DIV | EXC_OVERFLOW | EXC_UNDERFLOW;

pub(crate) fn load<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let (value, flags) = operand(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    if !x87.is_empty(7) {
        x87.push(value);
        return Ok(());
    }
    x87.raise(flags);
    if flags & !x87.control & EXC_INVALID != 0 {
        x87.set_cc(CC_C1, 0);
        return Ok(());
    }
    x87.push(if flags & EXC_INVALID != 0 {
        value.quiet()
    } else {
        value
    });
    Ok(())
}

pub(crate) fn constant<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let rc = x87.rounding();
    let value = match op.code.mnemonic() {
        Mnemonic::Fld1 => F80::ONE,
        Mnemonic::Fldz => F80::ZERO,
        Mnemonic::Fldpi => const_pi(rc),
        Mnemonic::Fldl2t => const_l2t(rc),
        Mnemonic::Fldl2e => const_l2e(rc),
        Mnemonic::Fldlg2 => const_lg2(rc),
        _ => const_ln2(rc),
    };
    x87.push(value);
    Ok(())
}

fn put<D, const N: usize>(
    engine: &mut Engine<D>,
    address: u64,
    bytes: [u8; N],
    flags: u16,
) -> Result<u16, Trap> {
    if flags & !engine.cpu.x87.control & STORE_FAULTS == 0 {
        let value = bytes
            .iter()
            .take(8)
            .rev()
            .fold(0, |value, &byte| value << 8 | u64::from(byte));
        engine.write(address, bytes, value)?;
    }
    Ok(flags)
}

pub(crate) fn store<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let (value, fault) = fetch(&engine.cpu.x87, 0);
    let control = engine.cpu.x87.control;
    let rc = if op.code.mnemonic() == Mnemonic::Fisttp {
        Rounding::Zero
    } else {
        engine.cpu.x87.rounding()
    };
    let address = if op.third == REG {
        0
    } else {
        engine.linear(op)
    };
    let flags = match op.third {
        REG => fault,
        M32 => {
            let (bits, flags) = value.to_f32(control);
            put(engine, address, bits.to_le_bytes(), flags | fault)?
        }
        M64 => {
            let (bits, flags) = value.to_f64(control);
            put(engine, address, bits.to_le_bytes(), flags | fault)?
        }
        M80 => put(engine, address, value.to_bytes(), fault)?,
        I16 => {
            let (bits, flags) = value.to_i16(rc);
            put(engine, address, bits.to_le_bytes(), flags | fault)?
        }
        I32 => {
            let (bits, flags) = value.to_i32(rc);
            put(engine, address, bits.to_le_bytes(), flags | fault)?
        }
        I64 => {
            let (bits, flags) = value.to_i64(rc);
            put(engine, address, bits.to_le_bytes(), flags | fault)?
        }
        _ => {
            let (bytes, flags) = value.to_bcd(rc);
            put(engine, address, bytes, flags | fault)?
        }
    };
    let x87 = &mut engine.cpu.x87;
    x87.raise(flags);
    x87.set_cc(CC_C1, flags);
    if flags & !x87.control & STORE_FAULTS == 0 {
        if op.third == REG {
            x87.set_st(op.first.into(), value);
        }
        pop(x87, op.extra);
    }
    Ok(())
}

pub(crate) fn exchange<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let index = op.second.into();
    let (top, top_fault) = fetch(x87, 0);
    let (other, other_fault) = fetch(x87, index);
    if accept(x87, top_fault | other_fault) {
        x87.set_st(0, other);
        x87.set_st(index, top);
    }
    Ok(())
}

pub(crate) fn conditional<D, const MASK: u64, const NEGATE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    begin(engine, op)?;
    let holds = (engine.cpu.flags.all() & MASK != 0) != NEGATE;
    let x87 = &mut engine.cpu.x87;
    let (source, fault) = fetch(x87, op.second.into());
    let (_, dest_fault) = fetch(x87, 0);
    let flags = fault | dest_fault;
    let value = if flags != 0 { F80::IND } else { source };
    if accept(x87, flags) && (holds || flags != 0) {
        x87.set_st(0, value);
    }
    Ok(())
}

pub(crate) fn free<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    x87.free(op.first.into());
    pop(x87, op.extra);
    Ok(())
}

pub(crate) fn step<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    if op.code.mnemonic() == Mnemonic::Fincstp {
        x87.inc_top();
    } else {
        x87.dec_top();
    }
    x87.set_cc(CC_C1, 0);
    Ok(())
}

pub(crate) fn wait<D>(engine: &mut Engine<D>, _: &Op<D>) -> Outcome {
    pending(engine)
}
