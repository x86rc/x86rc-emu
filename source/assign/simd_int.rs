use iced_x86::{EncodingKind, Instruction, Mnemonic as M, OpKind};

use crate::arch::cpu::{RDI, ZERO_REGISTER};
use crate::assign::operand::{
    by_width, effective_segment, segment_index, slot, vector_slot, width,
};
use crate::assign::Flow;
use crate::engine::block::{Handler, Mem, Op};
use crate::interpret::operand::{W16, W32, W64, W8};
use crate::interpret::simd::int::access::{
    broadcast, broadcast_lane, extract, extract_lane, gather, insert, insert_lane, load_scalar,
    mask_load, mask_move, mask_store, movemask, store,
};
use crate::interpret::simd::int::lanes as l;
use crate::interpret::simd::int::scalar::{crc32, popcnt};
use crate::interpret::simd::int::string::compare;
use crate::interpret::simd::int::{binary, blend, cross, extend, shift, test, Immediate};

macro_rules! pick {
    (@ $name:ident [$($g:ty),*] [$($done:tt),*]) => {
        $name::<D, $($g,)* $($done),*> as Handler<D>
    };
    (@ $name:ident [$($g:ty),*] [$($done:tt),*] $flag:expr $(, $rest:expr)*) => {
        if $flag {
            pick!(@ $name [$($g),*] [$($done,)* true] $($rest),*)
        } else {
            pick!(@ $name [$($g),*] [$($done,)* false] $($rest),*)
        }
    };
    ($name:ident [$($g:ty),*] $($flag:expr),+) => {
        pick!(@ $name [$($g),*] [] $($flag),+)
    };
}

pub(super) fn assign<D>(
    instruction: &Instruction,
    bits: u32,
    op: &mut Op<D>,
) -> Option<(Handler<D>, Flow)> {
    if instruction.encoding() == EncodingKind::EVEX {
        return None;
    }
    let (mut slots, mut count) = ([0; 4], 0);
    let (mut mem, mut immediate) = (false, false);
    let mut wide = instruction.is_vsib() && instruction.memory_index().is_ymm();
    for index in 0..instruction.op_count() {
        let value = match instruction.op_kind(index) {
            OpKind::Register => {
                let register = instruction.op_register(index);
                wide |= register.is_ymm();
                let vector = vector_slot(register).map(|(vector, _)| vector);
                vector.or_else(|| slot(register))?
            }
            OpKind::Memory => {
                mem = true;
                ZERO_REGISTER
            }
            kind @ (OpKind::MemorySegEDI | OpKind::MemorySegRDI) => {
                op.memory = Mem {
                    displacement: 0,
                    mask: if kind == OpKind::MemorySegEDI {
                        0xFFFF_FFFF
                    } else {
                        u64::MAX
                    },
                    base: RDI,
                    index: ZERO_REGISTER,
                    scale: 0,
                    segment: effective_segment(segment_index(instruction.memory_segment())?, bits),
                };
                ZERO_REGISTER
            }
            OpKind::Immediate8 => {
                immediate = true;
                op.immediate = instruction.immediate8().into();
                continue;
            }
            _ => return None,
        };
        *slots.get_mut(count)? = value;
        count += 1;
    }
    let slots = &slots[..count];
    let vex = instruction.encoding() == EncodingKind::VEX;
    let (&first, &last) = (slots.first()?, slots.last()?);
    op.first = first;
    op.second = if vex && slots.len() > 2 {
        slots[1]
    } else {
        first
    };
    op.third = last;
    let to_memory = instruction.op0_kind() == OpKind::Memory;
    let is_xmm = |index: u32| {
        instruction.op_kind(index) == OpKind::Register && instruction.op_register(index).is_xmm()
    };

    macro_rules! vector {
        ($name:ident $(, $g:ty)*) => {
            match (vex, wide, mem) {
                (false, _, false) => $name::<D, $($g,)* false, false, false> as Handler<D>,
                (false, _, true) => $name::<D, $($g,)* false, false, true>,
                (true, false, false) => $name::<D, $($g,)* true, false, false>,
                (true, false, true) => $name::<D, $($g,)* true, false, true>,
                (true, true, false) => $name::<D, $($g,)* true, true, false>,
                (true, true, true) => $name::<D, $($g,)* true, true, true>,
            }
        };
    }
    macro_rules! lane {
        ($lane:ty) => {
            vector!(binary, $lane)
        };
    }
    macro_rules! shifted {
        ($lane:ty) => {
            if immediate {
                vector!(binary, Immediate<$lane>)
            } else {
                vector!(shift, $lane)
            }
        };
    }

    let mnemonic = instruction.mnemonic();
    let run: Handler<D> = match mnemonic {
        M::Movdqa | M::Vmovdqa | M::Movdqu | M::Vmovdqu | M::Movntdq | M::Vmovntdq if to_memory => {
            pick!(store [] vex, wide, !matches!(mnemonic, M::Movdqu | M::Vmovdqu))
        }
        M::Movdqa | M::Vmovdqa | M::Movntdqa | M::Vmovntdqa => lane!(l::Move),
        M::Movdqu | M::Vmovdqu | M::Lddqu | M::Vlddqu => lane!(l::MoveUnaligned),
        M::Movd | M::Vmovd | M::Movq | M::Vmovq => {
            let quad = matches!(mnemonic, M::Movq | M::Vmovq);
            match (is_xmm(0), quad) {
                (true, _) if is_xmm(1) => lane!(l::Movq),
                (true, true) => pick!(load_scalar [W64] vex, mem),
                (true, false) => pick!(load_scalar [W32] vex, mem),
                (false, true) => pick!(extract [W64] vex, mem),
                (false, false) => pick!(extract [W32] vex, mem),
            }
        }
        M::Maskmovdqu | M::Vmaskmovdqu => {
            op.second = slots[1];
            pick!(mask_move [] vex)
        }
        M::Vpmaskmovd if to_memory => pick!(mask_store [W32] wide),
        M::Vpmaskmovq if to_memory => pick!(mask_store [W64] wide),
        M::Vpmaskmovd => pick!(mask_load [W32] wide),
        M::Vpmaskmovq => pick!(mask_load [W64] wide),
        M::Vpbroadcastb => pick!(broadcast [W8] wide, mem),
        M::Vpbroadcastw => pick!(broadcast [W16] wide, mem),
        M::Vpbroadcastd => pick!(broadcast [W32] wide, mem),
        M::Vpbroadcastq => pick!(broadcast [W64] wide, mem),
        M::Vbroadcasti128 => broadcast_lane::<D>,
        M::Vinserti128 => pick!(insert_lane [] mem),
        M::Vextracti128 => pick!(extract_lane [] mem),
        M::Vperm2i128 => pick!(cross [l::Vperm2i128] mem),
        M::Vpermd => pick!(cross [l::Vpermd] mem),
        M::Vpermq => pick!(cross [l::Vpermq] mem),
        M::Pmovsxbw | M::Vpmovsxbw => vector!(extend, i8, i16),
        M::Pmovsxbd | M::Vpmovsxbd => vector!(extend, i8, i32),
        M::Pmovsxbq | M::Vpmovsxbq => vector!(extend, i8, i64),
        M::Pmovsxwd | M::Vpmovsxwd => vector!(extend, i16, i32),
        M::Pmovsxwq | M::Vpmovsxwq => vector!(extend, i16, i64),
        M::Pmovsxdq | M::Vpmovsxdq => vector!(extend, i32, i64),
        M::Pmovzxbw | M::Vpmovzxbw => vector!(extend, u8, u16),
        M::Pmovzxbd | M::Vpmovzxbd => vector!(extend, u8, u32),
        M::Pmovzxbq | M::Vpmovzxbq => vector!(extend, u8, u64),
        M::Pmovzxwd | M::Vpmovzxwd => vector!(extend, u16, u32),
        M::Pmovzxwq | M::Vpmovzxwq => vector!(extend, u16, u64),
        M::Pmovzxdq | M::Vpmovzxdq => vector!(extend, u32, u64),
        M::Pmovmskb | M::Vpmovmskb => pick!(movemask [] vex, wide),
        M::Pinsrb | M::Vpinsrb => pick!(insert [W8] vex, mem),
        M::Pinsrw | M::Vpinsrw => pick!(insert [W16] vex, mem),
        M::Pinsrd | M::Vpinsrd => pick!(insert [W32] vex, mem),
        M::Pinsrq | M::Vpinsrq => pick!(insert [W64] vex, mem),
        M::Pextrb | M::Vpextrb => pick!(extract [W8] vex, mem),
        M::Pextrw | M::Vpextrw => pick!(extract [W16] vex, mem),
        M::Pextrd | M::Vpextrd => pick!(extract [W32] vex, mem),
        M::Pextrq | M::Vpextrq => pick!(extract [W64] vex, mem),
        M::Paddb | M::Vpaddb => lane!(l::Paddb),
        M::Paddw | M::Vpaddw => lane!(l::Paddw),
        M::Paddd | M::Vpaddd => lane!(l::Paddd),
        M::Paddq | M::Vpaddq => lane!(l::Paddq),
        M::Paddsb | M::Vpaddsb => lane!(l::Paddsb),
        M::Paddsw | M::Vpaddsw => lane!(l::Paddsw),
        M::Paddusb | M::Vpaddusb => lane!(l::Paddusb),
        M::Paddusw | M::Vpaddusw => lane!(l::Paddusw),
        M::Psubb | M::Vpsubb => lane!(l::Psubb),
        M::Psubw | M::Vpsubw => lane!(l::Psubw),
        M::Psubd | M::Vpsubd => lane!(l::Psubd),
        M::Psubq | M::Vpsubq => lane!(l::Psubq),
        M::Psubsb | M::Vpsubsb => lane!(l::Psubsb),
        M::Psubsw | M::Vpsubsw => lane!(l::Psubsw),
        M::Psubusb | M::Vpsubusb => lane!(l::Psubusb),
        M::Psubusw | M::Vpsubusw => lane!(l::Psubusw),
        M::Pmullw | M::Vpmullw => lane!(l::Pmullw),
        M::Pmulld | M::Vpmulld => lane!(l::Pmulld),
        M::Pmulhw | M::Vpmulhw => lane!(l::Pmulhw),
        M::Pmulhuw | M::Vpmulhuw => lane!(l::Pmulhuw),
        M::Pmulhrsw | M::Vpmulhrsw => lane!(l::Pmulhrsw),
        M::Pmuludq | M::Vpmuludq => lane!(l::Pmuludq),
        M::Pmuldq | M::Vpmuldq => lane!(l::Pmuldq),
        M::Pmaddwd | M::Vpmaddwd => lane!(l::Pmaddwd),
        M::Pmaddubsw | M::Vpmaddubsw => lane!(l::Pmaddubsw),
        M::Phaddw | M::Vphaddw => lane!(l::Phaddw),
        M::Phaddd | M::Vphaddd => lane!(l::Phaddd),
        M::Phaddsw | M::Vphaddsw => lane!(l::Phaddsw),
        M::Phsubw | M::Vphsubw => lane!(l::Phsubw),
        M::Phsubd | M::Vphsubd => lane!(l::Phsubd),
        M::Phsubsw | M::Vphsubsw => lane!(l::Phsubsw),
        M::Pavgb | M::Vpavgb => lane!(l::Pavgb),
        M::Pavgw | M::Vpavgw => lane!(l::Pavgw),
        M::Psadbw | M::Vpsadbw => lane!(l::Psadbw),
        M::Mpsadbw | M::Vmpsadbw => lane!(l::Mpsadbw),
        M::Phminposuw | M::Vphminposuw => lane!(l::Phminposuw),
        M::Pabsb | M::Vpabsb => lane!(l::Pabsb),
        M::Pabsw | M::Vpabsw => lane!(l::Pabsw),
        M::Pabsd | M::Vpabsd => lane!(l::Pabsd),
        M::Psignb | M::Vpsignb => lane!(l::Psignb),
        M::Psignw | M::Vpsignw => lane!(l::Psignw),
        M::Psignd | M::Vpsignd => lane!(l::Psignd),
        M::Pminsb | M::Vpminsb => lane!(l::Pminsb),
        M::Pminsw | M::Vpminsw => lane!(l::Pminsw),
        M::Pminsd | M::Vpminsd => lane!(l::Pminsd),
        M::Pminub | M::Vpminub => lane!(l::Pminub),
        M::Pminuw | M::Vpminuw => lane!(l::Pminuw),
        M::Pminud | M::Vpminud => lane!(l::Pminud),
        M::Pmaxsb | M::Vpmaxsb => lane!(l::Pmaxsb),
        M::Pmaxsw | M::Vpmaxsw => lane!(l::Pmaxsw),
        M::Pmaxsd | M::Vpmaxsd => lane!(l::Pmaxsd),
        M::Pmaxub | M::Vpmaxub => lane!(l::Pmaxub),
        M::Pmaxuw | M::Vpmaxuw => lane!(l::Pmaxuw),
        M::Pmaxud | M::Vpmaxud => lane!(l::Pmaxud),
        M::Pand | M::Vpand => lane!(l::Pand),
        M::Pandn | M::Vpandn => lane!(l::Pandn),
        M::Por | M::Vpor => lane!(l::Por),
        M::Pxor | M::Vpxor => lane!(l::Pxor),
        M::Ptest | M::Vptest => vector!(test),
        M::Pcmpeqb | M::Vpcmpeqb => lane!(l::Pcmpeqb),
        M::Pcmpeqw | M::Vpcmpeqw => lane!(l::Pcmpeqw),
        M::Pcmpeqd | M::Vpcmpeqd => lane!(l::Pcmpeqd),
        M::Pcmpeqq | M::Vpcmpeqq => lane!(l::Pcmpeqq),
        M::Pcmpgtb | M::Vpcmpgtb => lane!(l::Pcmpgtb),
        M::Pcmpgtw | M::Vpcmpgtw => lane!(l::Pcmpgtw),
        M::Pcmpgtd | M::Vpcmpgtd => lane!(l::Pcmpgtd),
        M::Pcmpgtq | M::Vpcmpgtq => lane!(l::Pcmpgtq),
        M::Psllw | M::Vpsllw => shifted!(l::Psllw),
        M::Pslld | M::Vpslld => shifted!(l::Pslld),
        M::Psllq | M::Vpsllq => shifted!(l::Psllq),
        M::Psrlw | M::Vpsrlw => shifted!(l::Psrlw),
        M::Psrld | M::Vpsrld => shifted!(l::Psrld),
        M::Psrlq | M::Vpsrlq => shifted!(l::Psrlq),
        M::Psraw | M::Vpsraw => shifted!(l::Psraw),
        M::Psrad | M::Vpsrad => shifted!(l::Psrad),
        M::Pslldq | M::Vpslldq => lane!(Immediate<l::Pslldq>),
        M::Psrldq | M::Vpsrldq => lane!(Immediate<l::Psrldq>),
        M::Vpsllvd => lane!(l::Vpsllvd),
        M::Vpsllvq => lane!(l::Vpsllvq),
        M::Vpsrlvd => lane!(l::Vpsrlvd),
        M::Vpsrlvq => lane!(l::Vpsrlvq),
        M::Vpsravd => lane!(l::Vpsravd),
        M::Packsswb | M::Vpacksswb => lane!(l::Packsswb),
        M::Packssdw | M::Vpackssdw => lane!(l::Packssdw),
        M::Packuswb | M::Vpackuswb => lane!(l::Packuswb),
        M::Packusdw | M::Vpackusdw => lane!(l::Packusdw),
        M::Punpcklbw | M::Vpunpcklbw => lane!(l::Punpcklbw),
        M::Punpcklwd | M::Vpunpcklwd => lane!(l::Punpcklwd),
        M::Punpckldq | M::Vpunpckldq => lane!(l::Punpckldq),
        M::Punpcklqdq | M::Vpunpcklqdq => lane!(l::Punpcklqdq),
        M::Punpckhbw | M::Vpunpckhbw => lane!(l::Punpckhbw),
        M::Punpckhwd | M::Vpunpckhwd => lane!(l::Punpckhwd),
        M::Punpckhdq | M::Vpunpckhdq => lane!(l::Punpckhdq),
        M::Punpckhqdq | M::Vpunpckhqdq => lane!(l::Punpckhqdq),
        M::Pshufd | M::Vpshufd => lane!(l::Pshufd),
        M::Pshuflw | M::Vpshuflw => lane!(l::Pshuflw),
        M::Pshufhw | M::Vpshufhw => lane!(l::Pshufhw),
        M::Pshufb | M::Vpshufb => lane!(l::Pshufb),
        M::Pblendw | M::Vpblendw => lane!(l::Pblendw),
        M::Vpblendd => lane!(l::Vpblendd),
        M::Palignr | M::Vpalignr => lane!(l::Palignr),
        M::Pblendvb => {
            op.extra = 0;
            vector!(blend)
        }
        M::Vpblendvb => {
            op.third = slots[2];
            op.extra = slots[3];
            vector!(blend)
        }
        M::Pcmpestri
        | M::Pcmpestri64
        | M::Pcmpestrm
        | M::Pcmpestrm64
        | M::Pcmpistri
        | M::Pcmpistrm
        | M::Vpcmpestri
        | M::Vpcmpestri64
        | M::Vpcmpestrm
        | M::Vpcmpestrm64
        | M::Vpcmpistri
        | M::Vpcmpistrm => {
            let explicit = !matches!(
                mnemonic,
                M::Pcmpistri | M::Pcmpistrm | M::Vpcmpistri | M::Vpcmpistrm
            );
            let index = matches!(
                mnemonic,
                M::Pcmpestri
                    | M::Pcmpestri64
                    | M::Pcmpistri
                    | M::Vpcmpestri
                    | M::Vpcmpestri64
                    | M::Vpcmpistri
            );
            op.extra = u8::from(matches!(
                mnemonic,
                M::Pcmpestri64 | M::Pcmpestrm64 | M::Vpcmpestri64 | M::Vpcmpestrm64
            ));
            pick!(compare [] explicit, index, vex, mem)
        }
        M::Crc32 if mem => by_width!(width(instruction, 1), crc32, true),
        M::Crc32 => by_width!(width(instruction, 1), crc32, false),
        M::Popcnt if mem => by_width!(width(instruction, 0), popcnt, true),
        M::Popcnt => by_width!(width(instruction, 0), popcnt, false),
        M::Aesenc | M::Vaesenc => lane!(l::Aesenc),
        M::Aesenclast | M::Vaesenclast => lane!(l::Aesenclast),
        M::Aesdec | M::Vaesdec => lane!(l::Aesdec),
        M::Aesdeclast | M::Vaesdeclast => lane!(l::Aesdeclast),
        M::Aesimc | M::Vaesimc => lane!(l::Aesimc),
        M::Aeskeygenassist | M::Vaeskeygenassist => lane!(l::Aeskeygenassist),
        M::Pclmulqdq | M::Vpclmulqdq => lane!(l::Pclmulqdq),
        M::Vpgatherdd => pick!(gather [W32, W32] wide),
        M::Vpgatherdq => pick!(gather [W64, W32] wide),
        M::Vpgatherqd => pick!(gather [W32, W64] wide),
        M::Vpgatherqq => pick!(gather [W64, W64] wide),
        _ => return None,
    };
    Some((run, Flow::Next))
}
