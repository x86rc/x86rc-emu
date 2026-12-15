use iced_x86::{Instruction, Mnemonic, OpKind};

use crate::assign::operand::{by_width, effective_segment, segment_index};
use crate::assign::Flow;
use crate::engine::block::{Handler, Op};
use crate::interpret::operand::{W16, W32, W64, W8};
use crate::interpret::string::{
    compare_string, load_string, move_string, scan_string, store_string, REPEAT_NONE,
    REPEAT_WHILE_DIFFERENT, REPEAT_WHILE_EQUAL,
};

fn string_handler<D>(instruction: &Instruction, bits: u32, address: u32) -> Option<Handler<D>> {
    macro_rules! pick {
        ($name:ident) => {
            match address {
                64 => by_width!(bits, $name, W64),
                32 => by_width!(bits, $name, W32),
                _ => return None,
            }
        };
    }
    Some(match instruction.mnemonic() {
        Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsd | Mnemonic::Movsq => pick!(move_string),
        Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd | Mnemonic::Stosq => {
            pick!(store_string)
        }
        Mnemonic::Lodsb | Mnemonic::Lodsw | Mnemonic::Lodsd | Mnemonic::Lodsq => pick!(load_string),
        Mnemonic::Cmpsb | Mnemonic::Cmpsw | Mnemonic::Cmpsd | Mnemonic::Cmpsq => {
            pick!(compare_string)
        }
        _ => pick!(scan_string),
    })
}

fn string_address(instruction: &Instruction) -> u32 {
    (0..instruction.op_count())
        .map(|index| match instruction.op_kind(index) {
            OpKind::MemorySegRSI | OpKind::MemoryESRDI => 64,
            OpKind::MemorySegESI | OpKind::MemoryESEDI => 32,
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

pub(super) fn assign<D>(
    instruction: &Instruction,
    bits: u32,
    op: &mut Op<D>,
) -> Option<(Handler<D>, Flow)> {
    let mnemonic = instruction.mnemonic();
    let mut flow = Flow::Next;
    let run: Handler<D> = match mnemonic {
        Mnemonic::Movsb
        | Mnemonic::Movsw
        | Mnemonic::Movsd
        | Mnemonic::Movsq
        | Mnemonic::Stosb
        | Mnemonic::Stosw
        | Mnemonic::Stosd
        | Mnemonic::Stosq
        | Mnemonic::Lodsb
        | Mnemonic::Lodsw
        | Mnemonic::Lodsd
        | Mnemonic::Lodsq
        | Mnemonic::Cmpsb
        | Mnemonic::Cmpsw
        | Mnemonic::Cmpsd
        | Mnemonic::Cmpsq
        | Mnemonic::Scasb
        | Mnemonic::Scasw
        | Mnemonic::Scasd
        | Mnemonic::Scasq => {
            let address = string_address(instruction);
            if address == 0 {
                return None;
            }
            let compares = matches!(
                mnemonic,
                Mnemonic::Cmpsb
                    | Mnemonic::Cmpsw
                    | Mnemonic::Cmpsd
                    | Mnemonic::Cmpsq
                    | Mnemonic::Scasb
                    | Mnemonic::Scasw
                    | Mnemonic::Scasd
                    | Mnemonic::Scasq
            );
            op.extra = if instruction.has_repne_prefix() && compares {
                REPEAT_WHILE_DIFFERENT
            } else if instruction.has_rep_prefix() || instruction.has_repne_prefix() {
                REPEAT_WHILE_EQUAL
            } else {
                REPEAT_NONE
            };
            if op.extra != REPEAT_NONE {
                flow = Flow::End;
            }
            let segment = segment_index(instruction.memory_segment())?;
            op.memory.segment = effective_segment(segment, bits);
            let size = instruction.memory_size().size() as u32 * 8;
            string_handler::<D>(instruction, size, address)?
        }
        _ => return None,
    };
    Some((run, flow))
}
