mod arithmetic;
mod bmi;
mod control;
mod evex_fp;
mod evex_int;
pub(crate) mod flag_state;
mod operand;
mod opmask;
mod shift;
mod simd_fp;
mod simd_int;
mod string;
mod system;
mod transfer;
mod x87;

use iced_x86::{Code, Instruction, Mnemonic, OpKind};

use crate::arch::cpu::{ZERO_BASE, ZERO_REGISTER};
use crate::assign::flag_state::{next_flag_state, FlagState};
use crate::assign::operand::{kind, memory, slot, width, Kind};
use crate::engine::block::{Mem, Op};
use crate::interpret::system::{invalid, nothing, unsupported};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Flow {
    Next,
    End,
    Jump,
}

const NO_MEMORY: Mem = Mem {
    displacement: 0,
    mask: u64::MAX,
    base: ZERO_REGISTER,
    index: ZERO_REGISTER,
    scale: 0,
    segment: ZERO_BASE,
};

fn assign<D>(instruction: &Instruction, bits: u32, op: &mut Op<D>) -> Option<Flow> {
    let kinds = [
        kind(instruction, 0),
        kind(instruction, 1),
        kind(instruction, 2),
    ];
    let size = width(instruction, 0);
    for (index, kind) in kinds.into_iter().enumerate() {
        let index = index as u32;
        match kind {
            Kind::Register => {
                let register = slot(instruction.op_register(index))?;
                match index {
                    0 => op.first = register,
                    1 => op.second = register,
                    _ => op.extra = register,
                }
            }
            Kind::Immediate => op.immediate = instruction.immediate(index),
            _ => {}
        }
    }
    let mnemonic = instruction.mnemonic();
    let (run, flow) = arithmetic::assign(instruction, kinds, size, op)
        .or_else(|| bmi::assign(instruction, kinds, size, op))
        .or_else(|| shift::assign(mnemonic, kinds, size, op))
        .or_else(|| transfer::assign(instruction, bits, kinds, size, op))
        .or_else(|| control::assign(instruction, bits, kinds, size, op))
        .or_else(|| string::assign(instruction, bits, op))
        .or_else(|| system::assign(mnemonic, op))
        .or_else(|| x87::assign(instruction, bits, op))
        .or_else(|| simd_fp::assign(instruction, bits, op))
        .or_else(|| simd_int::assign(instruction, bits, op))
        .or_else(|| opmask::assign(instruction, bits, op))
        .or_else(|| evex_fp::assign(instruction, bits, op))
        .or_else(|| evex_int::assign(instruction, bits, op))?;
    op.run = run;
    Some(flow)
}

pub(crate) fn operation<D>(
    instruction: &Instruction,
    bits: u32,
    state: &mut FlagState,
) -> (Op<D>, Flow) {
    let mut op = Op {
        run: unsupported::<D>,
        ip: instruction.ip(),
        next: instruction.next_ip(),
        immediate: 0,
        memory: NO_MEMORY,
        first: ZERO_REGISTER,
        second: ZERO_REGISTER,
        third: ZERO_REGISTER,
        extra: 0,
        evex: 0,
        code: instruction.code(),
    };
    if instruction.is_invalid() {
        op.run = invalid::<D>;
        return (op, Flow::Jump);
    }
    let has_memory =
        (0..instruction.op_count()).any(|index| instruction.op_kind(index) == OpKind::Memory);
    if has_memory {
        match memory(instruction, bits) {
            Some(memory) => op.memory = memory,
            None => return (op, Flow::Jump),
        }
    }
    match assign(instruction, bits, &mut op) {
        Some(flow) => {
            let tests_bit = matches!(
                instruction.mnemonic(),
                Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
            );
            if tests_bit {
                op.extra = u8::from(*state != FlagState::Unknown);
            }
            *state = next_flag_state(instruction, *state);
            (op, flow)
        }
        None => {
            op.run = unsupported::<D>;
            (op, Flow::Jump)
        }
    }
}

pub(crate) fn fall_through<D>(address: u64) -> Op<D> {
    Op {
        run: nothing::<D>,
        ip: address,
        next: address,
        immediate: 0,
        memory: NO_MEMORY,
        first: ZERO_REGISTER,
        second: ZERO_REGISTER,
        third: ZERO_REGISTER,
        extra: 0,
        evex: 0,
        code: Code::INVALID,
    }
}
