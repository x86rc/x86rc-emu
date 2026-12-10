use iced_x86::Mnemonic;

use super::{accept, begin, fetch, operand, overflow, pop, settle, FAULTS, STACK_FAULT};
use crate::arch::f80::{
    CC_C0, CC_C1, CC_C2, CC_C3, EXC_DENORMAL, EXC_INVALID, EXC_STACK, EXC_ZERO_DIV, F80,
};
use crate::arch::flags::{LazyFlags, CARRY, PARITY, ZERO};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::Outcome;

const UNORDERED: u16 = CC_C3 | CC_C2 | CC_C0;

fn merge(dest: F80, source: F80, flags: u16, convert: u16) -> u16 {
    if dest.is_nan()
        || dest.is_unsupported()
        || source.is_nan()
        || flags & (EXC_INVALID | EXC_ZERO_DIV) != 0
    {
        flags | convert & !EXC_DENORMAL
    } else {
        flags | convert
    }
}

pub(crate) fn binary<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let (source, convert) = operand(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let (dest, fault) = fetch(x87, op.first.into());
    let control = x87.control;
    let (result, flags) = if (convert | fault) & EXC_STACK != 0 {
        (F80::IND, STACK_FAULT)
    } else {
        let (result, flags) = match op.code.mnemonic() {
            Mnemonic::Fadd | Mnemonic::Faddp | Mnemonic::Fiadd => dest.add(source, control),
            Mnemonic::Fsub | Mnemonic::Fsubp | Mnemonic::Fisub => dest.sub(source, control),
            Mnemonic::Fsubr | Mnemonic::Fsubrp | Mnemonic::Fisubr => source.sub(dest, control),
            Mnemonic::Fmul | Mnemonic::Fmulp | Mnemonic::Fimul => dest.mul(source, control),
            Mnemonic::Fdiv | Mnemonic::Fdivp | Mnemonic::Fidiv => dest.div(source, control),
            Mnemonic::Fdivr | Mnemonic::Fdivrp | Mnemonic::Fidivr => source.div(dest, control),
            Mnemonic::Fscale => dest.scale(source, control),
            Mnemonic::Fpatan => F80::atan2(dest, source, control),
            Mnemonic::Fyl2x => F80::fyl2x(dest, source, control),
            _ => F80::fyl2xp1(dest, source, control),
        };
        (result, merge(dest, source, flags, convert))
    };
    settle(x87, op.first.into(), result, flags, op.extra);
    Ok(())
}

pub(crate) fn unary<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let (value, fault) = fetch(x87, 0);
    let control = x87.control;
    let (result, flags) = if fault != 0 {
        (F80::IND, fault)
    } else {
        match op.code.mnemonic() {
            Mnemonic::Fabs => (value.abs(), 0),
            Mnemonic::Fchs => (value.neg(), 0),
            Mnemonic::Fsqrt => value.sqrt(control),
            Mnemonic::Frndint => value.round_to_int(x87.rounding()),
            _ => value.f2xm1(control),
        }
    };
    settle(x87, 0, result, flags, 0);
    Ok(())
}

pub(crate) fn remainder<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let (dividend, left) = fetch(x87, 0);
    let (divisor, right) = fetch(x87, 1);
    let (result, cc, flags) = if left | right != 0 {
        (F80::IND, 0, STACK_FAULT)
    } else {
        dividend.rem(divisor, op.code.mnemonic() == Mnemonic::Fprem1)
    };
    if accept(x87, flags) {
        x87.set_st(0, result);
        x87.set_cc(CC_C0 | CC_C1 | CC_C2 | CC_C3, cc);
    }
    Ok(())
}

pub(crate) fn extract<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let (value, fault) = fetch(x87, 0);
    if fault == 0 && overflow(x87) {
        return Ok(());
    }
    let (exponent, significand, flags) = if fault != 0 {
        (F80::IND, F80::IND, fault)
    } else {
        value.extract()
    };
    if accept(x87, flags) {
        x87.set_st(0, exponent);
        x87.push(significand);
    }
    Ok(())
}

pub(crate) fn compare<D, const EFLAGS: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let (source, convert) = operand(engine, op)?;
    let quiet = matches!(
        op.code.mnemonic(),
        Mnemonic::Fucom
            | Mnemonic::Fucomp
            | Mnemonic::Fucompp
            | Mnemonic::Fucomi
            | Mnemonic::Fucomip
    );
    let x87 = &mut engine.cpu.x87;
    let (dest, fault) = fetch(x87, 0);
    let (cc, flags) = if (convert | fault) & EXC_STACK != 0 {
        (UNORDERED, STACK_FAULT)
    } else {
        let (cc, flags) = dest.compare(source, quiet);
        (cc, merge(dest, source, flags, convert))
    };
    let fault = flags & !x87.control & FAULTS != 0;
    x87.raise(flags);
    if !EFLAGS || flags & EXC_STACK != 0 {
        x87.set_cc(CC_C1, 0);
    }
    if EFLAGS {
        let bit = |mask: u16, flag: u64| u64::from(cc & mask != 0) * flag;
        engine.cpu.flags =
            LazyFlags::from_eflags(bit(CC_C3, ZERO) | bit(CC_C2, PARITY) | bit(CC_C0, CARRY));
    } else {
        x87.set_cc(UNORDERED, cc);
    }
    if !fault {
        pop(&mut engine.cpu.x87, op.extra);
    }
    Ok(())
}

pub(crate) fn examine<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let cc = x87.st(0).fxam(x87.is_empty(0));
    x87.set_cc(UNORDERED | CC_C1, cc);
    Ok(())
}
