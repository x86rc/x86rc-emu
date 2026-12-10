use iced_x86::Mnemonic;

use super::{accept, begin, fetch, overflow};
use crate::arch::f80::{CC_C1, CC_C2, F80};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::Outcome;

pub(crate) fn trig<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    begin(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    let (value, fault) = fetch(x87, 0);
    let mnemonic = op.code.mnemonic();
    let pushes = matches!(mnemonic, Mnemonic::Fsincos | Mnemonic::Fptan);
    if pushes && fault == 0 && overflow(x87) {
        return Ok(());
    }
    let control = x87.control;
    let (first, second, cc, flags) = if fault != 0 {
        (F80::IND, F80::IND, 0, fault)
    } else {
        match mnemonic {
            Mnemonic::Fsin => {
                let (sin, cc, flags) = value.sin(control);
                (sin, sin, cc, flags)
            }
            Mnemonic::Fcos => {
                let (cos, cc, flags) = value.cos(control);
                (cos, cos, cc, flags)
            }
            Mnemonic::Fsincos => value.sincos(control),
            _ => {
                let (tan, cc, flags) = value.tan(control);
                (tan, if tan.is_nan() { tan } else { F80::ONE }, cc, flags)
            }
        }
    };
    if !accept(x87, flags) {
        return Ok(());
    }
    x87.set_cc(CC_C2, cc);
    if cc & CC_C2 != 0 {
        return Ok(());
    }
    x87.set_st(0, first);
    if pushes {
        x87.push(second);
    }
    x87.set_cc(CC_C1, cc);
    Ok(())
}
