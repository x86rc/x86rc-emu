use iced_x86::{EncodingKind, Instruction, Mnemonic as M, OpKind};

use crate::arch::cpu::ZERO_REGISTER;
use crate::assign::operand::{by_width, evex_vector_slot, k_slot, pack_evex, slot};
use crate::assign::Flow;
use crate::engine::block::{Handler, Op};
use crate::interpret::operand::{W16, W32, W64, W8};
use crate::interpret::simd::opmask::{
    broadcastm, gf2p8, kbinary, kmov, kshift, ktest, pmov2m, pmovm2, ADD, AFFINE, AFFINE_INVERSE,
    AND, ANDN, EVEX, GPR, K, LEGACY, MEMORY, MUL, NOT, OR, UNPACK, VEX, XNOR, XOR,
};

pub(super) fn assign<D>(
    instruction: &Instruction,
    _bits: u32,
    op: &mut Op<D>,
) -> Option<(Handler<D>, Flow)> {
    let mnemonic = instruction.mnemonic();
    let bits = match mnemonic {
        M::Kmovb | M::Kaddb | M::Kandb | M::Kandnb | M::Korb | M::Kxorb | M::Kxnorb | M::Knotb => 8,
        M::Kshiftlb | M::Kshiftrb | M::Kortestb | M::Ktestb => 8,
        M::Kmovw | M::Kaddw | M::Kandw | M::Kandnw | M::Korw | M::Kxorw | M::Kxnorw | M::Knotw => {
            16
        }
        M::Kshiftlw | M::Kshiftrw | M::Kortestw | M::Ktestw | M::Kunpckbw => 16,
        M::Kmovd | M::Kaddd | M::Kandd | M::Kandnd | M::Kord | M::Kxord | M::Kxnord | M::Knotd => {
            32
        }
        M::Kshiftld | M::Kshiftrd | M::Kortestd | M::Ktestd | M::Kunpckwd => 32,
        M::Kmovq | M::Kaddq | M::Kandq | M::Kandnq | M::Korq | M::Kxorq | M::Kxnorq | M::Knotq => {
            64
        }
        M::Kshiftlq | M::Kshiftrq | M::Kortestq | M::Ktestq | M::Kunpckdq => 64,
        _ => 0,
    };
    let (mut slots, mut count, mut mem, mut width, mut immediate) = ([0; 3], 0, false, 0, 0);
    for index in 0..instruction.op_count() {
        let value = match instruction.op_kind(index) {
            OpKind::Register => {
                let register = instruction.op_register(index);
                let vector = evex_vector_slot(register).map(|(vector, size)| {
                    width = width.max(size);
                    vector
                });
                k_slot(register).or(vector).or_else(|| slot(register))?
            }
            OpKind::Memory => {
                mem = true;
                ZERO_REGISTER
            }
            OpKind::Immediate8 => {
                immediate = instruction.immediate8().into();
                continue;
            }
            _ => return None,
        };
        *slots.get_mut(count)? = value;
        count += 1;
    }
    let (&first, &last) = (slots[..count].first()?, slots[..count].last()?);
    let place = |index| match instruction.op_kind(index) {
        OpKind::Memory => MEMORY,
        _ if instruction.op_register(index).is_k() => K,
        _ => GPR,
    };
    let encoding = match instruction.encoding() {
        EncodingKind::Legacy => LEGACY,
        EncodingKind::VEX => VEX,
        _ => EVEX,
    };

    macro_rules! gf {
        ($op:ident) => {
            match (encoding, mem) {
                (LEGACY, false) => gf2p8::<D, $op, LEGACY, false> as Handler<D>,
                (LEGACY, true) => gf2p8::<D, $op, LEGACY, true>,
                (VEX, false) => gf2p8::<D, $op, VEX, false>,
                (VEX, true) => gf2p8::<D, $op, VEX, true>,
                (_, false) => gf2p8::<D, $op, EVEX, false>,
                (_, true) => gf2p8::<D, $op, EVEX, true>,
            }
        };
    }

    let run: Handler<D> = match mnemonic {
        M::Kmovb | M::Kmovw | M::Kmovd | M::Kmovq => match (place(1), place(0)) {
            (MEMORY, _) => by_width!(bits, kmov, MEMORY, K),
            (_, MEMORY) => by_width!(bits, kmov, K, MEMORY),
            (GPR, _) => by_width!(bits, kmov, GPR, K),
            (_, GPR) => by_width!(bits, kmov, K, GPR),
            _ => by_width!(bits, kmov, K, K),
        },
        M::Kaddb | M::Kaddw | M::Kaddd | M::Kaddq => by_width!(bits, kbinary, ADD),
        M::Kandb | M::Kandw | M::Kandd | M::Kandq => by_width!(bits, kbinary, AND),
        M::Kandnb | M::Kandnw | M::Kandnd | M::Kandnq => by_width!(bits, kbinary, ANDN),
        M::Korb | M::Korw | M::Kord | M::Korq => by_width!(bits, kbinary, OR),
        M::Kxorb | M::Kxorw | M::Kxord | M::Kxorq => by_width!(bits, kbinary, XOR),
        M::Kxnorb | M::Kxnorw | M::Kxnord | M::Kxnorq => by_width!(bits, kbinary, XNOR),
        M::Knotb | M::Knotw | M::Knotd | M::Knotq => by_width!(bits, kbinary, NOT),
        M::Kunpckbw | M::Kunpckwd | M::Kunpckdq => by_width!(bits, kbinary, UNPACK),
        M::Kshiftlb | M::Kshiftlw | M::Kshiftld | M::Kshiftlq => by_width!(bits, kshift, true),
        M::Kshiftrb | M::Kshiftrw | M::Kshiftrd | M::Kshiftrq => by_width!(bits, kshift, false),
        M::Kortestb | M::Kortestw | M::Kortestd | M::Kortestq => by_width!(bits, ktest, true),
        M::Ktestb | M::Ktestw | M::Ktestd | M::Ktestq => by_width!(bits, ktest, false),
        M::Vpmovm2b => pmovm2::<D, 1>,
        M::Vpmovm2w => pmovm2::<D, 2>,
        M::Vpmovm2d => pmovm2::<D, 4>,
        M::Vpmovm2q => pmovm2::<D, 8>,
        M::Vpmovb2m => pmov2m::<D, 1>,
        M::Vpmovw2m => pmov2m::<D, 2>,
        M::Vpmovd2m => pmov2m::<D, 4>,
        M::Vpmovq2m => pmov2m::<D, 8>,
        M::Vpbroadcastmb2q => broadcastm::<D, 8>,
        M::Vpbroadcastmw2d => broadcastm::<D, 4>,
        M::Gf2p8mulb | M::Vgf2p8mulb => gf!(MUL),
        M::Gf2p8affineqb | M::Vgf2p8affineqb => gf!(AFFINE),
        M::Gf2p8affineinvqb | M::Vgf2p8affineinvqb => gf!(AFFINE_INVERSE),
        _ => return None,
    };
    op.first = first;
    op.second = if count > 2 { slots[1] } else { first };
    op.third = last;
    op.extra = width;
    op.evex = pack_evex(instruction);
    op.immediate = immediate;
    Some((run, Flow::Next))
}
