use iced_x86::{EncodingKind, Instruction, Mnemonic as M, OpKind};

use crate::arch::cpu::ZERO_REGISTER;
use crate::assign::operand::{evex_vector_slot, k_slot, pack_evex, slot};
use crate::assign::Flow;
use crate::engine::block::{Handler, Op};
use crate::interpret::operand::{W16, W32, W64, W8};
use crate::interpret::simd::evex_int::access::{
    broadcast, broadcast_block, compress, expand, extend, extract, extract_block, insert,
    insert_block, load_scalar, narrow, store,
};
use crate::interpret::simd::evex_int::gather::{gather, scatter};
use crate::interpret::simd::evex_int::ops::{
    Abs, Align, Cmp, Conflict, Dbpsadbw, Dpbusd, Dpbusds, Dpwssd, Dpwssds, Lanes, Lzcnt,
    Madd52High, Madd52Low, MaxS, MaxU, MinS, MinU, Move, Mull, Multishift, Perm, PermImm, Permi2,
    Permt2, Popcnt, Psraq, Ptest, Rol, Rolv, Ror, Rorv, Shld, Shldv, Shrd, Shrdv, Shuf, Shufbit,
    Sllv, Srav, Srlv, Ternlog,
};
use crate::interpret::simd::evex_int::{binary, blend, compare, shift};
use crate::interpret::simd::int::lanes as l;
use crate::interpret::simd::int::Immediate;

pub(super) fn assign<D>(
    instruction: &Instruction,
    _bits: u32,
    op: &mut Op<D>,
) -> Option<(Handler<D>, Flow)> {
    if instruction.encoding() != EncodingKind::EVEX {
        return None;
    }
    let (mut slots, mut count, mut width) = ([0; 3], 0, 0);
    let (mut mem, mut gpr, mut immediate) = (false, false, false);
    for index in 0..instruction.op_count() {
        let value = match instruction.op_kind(index) {
            OpKind::Register => {
                let register = instruction.op_register(index);
                if let Some((vector, size)) = evex_vector_slot(register) {
                    width = width.max(size);
                    vector
                } else if let Some(mask) = k_slot(register) {
                    mask
                } else {
                    gpr = true;
                    slot(register)?
                }
            }
            OpKind::Memory => {
                mem = true;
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
    if instruction.is_vsib() {
        width = width.max(evex_vector_slot(instruction.memory_index())?.1);
    }
    op.first = slots[0];
    op.second = if count > 2 { slots[1] } else { slots[0] };
    op.third = slots[count.checked_sub(1)?];
    op.evex = pack_evex(instruction);
    let quad = instruction.is_broadcast() && instruction.memory_size().element_size() == 8;
    op.extra = width | u8::from(quad) << 2;
    let to_memory = instruction.op0_kind() == OpKind::Memory;

    macro_rules! pick {
        ($name:ident $(, $g:ty)* $(; $($c:expr),+)?) => {
            if mem {
                $name::<D, $($g,)* $($({ $c },)+)? true> as Handler<D>
            } else {
                $name::<D, $($g,)* $($({ $c },)+)? false>
            }
        };
    }
    macro_rules! lane {
        ($lane:ty, $bits:literal) => {
            pick!(binary, Lanes<$lane, $bits, true>)
        };
    }
    macro_rules! whole {
        ($lane:ty, $bits:literal) => {
            pick!(binary, Lanes<$lane, $bits, false>)
        };
    }
    macro_rules! vector {
        ($kind:ty) => {
            pick!(binary, $kind)
        };
    }
    macro_rules! shifted {
        ($lane:ty, $bits:literal) => {
            if immediate {
                lane!(Immediate<$lane>, $bits)
            } else {
                pick!(shift, $lane; $bits)
            }
        };
    }
    macro_rules! scalar {
        ($bits:literal) => {
            if gpr {
                broadcast::<D, $bits, true, false> as Handler<D>
            } else {
                pick!(broadcast; $bits, false)
            }
        };
    }
    macro_rules! test {
        ($kind:ty, $predicate:literal) => {{
            op.immediate = $predicate;
            pick!(compare, $kind)
        }};
    }

    let mnemonic = instruction.mnemonic();
    let run: Handler<D> = match mnemonic {
        M::Vmovdqa32 if to_memory => store::<D, 32, true>,
        M::Vmovdqa64 | M::Vmovntdq if to_memory => store::<D, 64, true>,
        M::Vmovdqu8 if to_memory => store::<D, 8, false>,
        M::Vmovdqu16 if to_memory => store::<D, 16, false>,
        M::Vmovdqu32 if to_memory => store::<D, 32, false>,
        M::Vmovdqu64 if to_memory => store::<D, 64, false>,
        M::Vmovdqa32 => vector!(Move<32, true>),
        M::Vmovdqa64 | M::Vmovntdqa => vector!(Move<64, true>),
        M::Vmovdqu8 => vector!(Move<8, false>),
        M::Vmovdqu16 => vector!(Move<16, false>),
        M::Vmovdqu32 => vector!(Move<32, false>),
        M::Vmovdqu64 => vector!(Move<64, false>),
        M::Vmovd | M::Vmovq => {
            let xmm = |index| {
                instruction.op_kind(index) == OpKind::Register
                    && instruction.op_register(index).is_xmm()
            };
            match (xmm(0), mnemonic == M::Vmovq) {
                (true, true) if xmm(1) => lane!(l::Movq, 64),
                (true, true) => pick!(load_scalar, W64),
                (true, false) => pick!(load_scalar, W32),
                (false, true) => pick!(extract, W64),
                (false, false) => pick!(extract, W32),
            }
        }
        M::Vpinsrb => pick!(insert, W8),
        M::Vpinsrw => pick!(insert, W16),
        M::Vpinsrd => pick!(insert, W32),
        M::Vpinsrq => pick!(insert, W64),
        M::Vpextrb => pick!(extract, W8),
        M::Vpextrw => pick!(extract, W16),
        M::Vpextrd => pick!(extract, W32),
        M::Vpextrq => pick!(extract, W64),
        M::Vpmovwb => pick!(narrow; 16, 8, 0),
        M::Vpmovswb => pick!(narrow; 16, 8, 1),
        M::Vpmovuswb => pick!(narrow; 16, 8, 2),
        M::Vpmovdb => pick!(narrow; 32, 8, 0),
        M::Vpmovsdb => pick!(narrow; 32, 8, 1),
        M::Vpmovusdb => pick!(narrow; 32, 8, 2),
        M::Vpmovdw => pick!(narrow; 32, 16, 0),
        M::Vpmovsdw => pick!(narrow; 32, 16, 1),
        M::Vpmovusdw => pick!(narrow; 32, 16, 2),
        M::Vpmovqb => pick!(narrow; 64, 8, 0),
        M::Vpmovsqb => pick!(narrow; 64, 8, 1),
        M::Vpmovusqb => pick!(narrow; 64, 8, 2),
        M::Vpmovqw => pick!(narrow; 64, 16, 0),
        M::Vpmovsqw => pick!(narrow; 64, 16, 1),
        M::Vpmovusqw => pick!(narrow; 64, 16, 2),
        M::Vpmovqd => pick!(narrow; 64, 32, 0),
        M::Vpmovsqd => pick!(narrow; 64, 32, 1),
        M::Vpmovusqd => pick!(narrow; 64, 32, 2),
        M::Vpmovsxbw => pick!(extend; 8, 16, true),
        M::Vpmovsxbd => pick!(extend; 8, 32, true),
        M::Vpmovsxbq => pick!(extend; 8, 64, true),
        M::Vpmovsxwd => pick!(extend; 16, 32, true),
        M::Vpmovsxwq => pick!(extend; 16, 64, true),
        M::Vpmovsxdq => pick!(extend; 32, 64, true),
        M::Vpmovzxbw => pick!(extend; 8, 16, false),
        M::Vpmovzxbd => pick!(extend; 8, 32, false),
        M::Vpmovzxbq => pick!(extend; 8, 64, false),
        M::Vpmovzxwd => pick!(extend; 16, 32, false),
        M::Vpmovzxwq => pick!(extend; 16, 64, false),
        M::Vpmovzxdq => pick!(extend; 32, 64, false),
        M::Vpbroadcastb => scalar!(8),
        M::Vpbroadcastw => scalar!(16),
        M::Vpbroadcastd => scalar!(32),
        M::Vpbroadcastq => scalar!(64),
        M::Vbroadcasti32x2 => pick!(broadcast_block; 8, 32),
        M::Vbroadcasti32x4 => pick!(broadcast_block; 16, 32),
        M::Vbroadcasti64x2 => pick!(broadcast_block; 16, 64),
        M::Vbroadcasti32x8 => pick!(broadcast_block; 32, 32),
        M::Vbroadcasti64x4 => pick!(broadcast_block; 32, 64),
        M::Vinserti32x4 => pick!(insert_block; 16, 32),
        M::Vinserti64x2 => pick!(insert_block; 16, 64),
        M::Vinserti32x8 => pick!(insert_block; 32, 32),
        M::Vinserti64x4 => pick!(insert_block; 32, 64),
        M::Vextracti32x4 => pick!(extract_block; 16, 32),
        M::Vextracti64x2 => pick!(extract_block; 16, 64),
        M::Vextracti32x8 => pick!(extract_block; 32, 32),
        M::Vextracti64x4 => pick!(extract_block; 32, 64),
        M::Vpaddb => lane!(l::Paddb, 8),
        M::Vpaddw => lane!(l::Paddw, 16),
        M::Vpaddd => lane!(l::Paddd, 32),
        M::Vpaddq => lane!(l::Paddq, 64),
        M::Vpaddsb => lane!(l::Paddsb, 8),
        M::Vpaddsw => lane!(l::Paddsw, 16),
        M::Vpaddusb => lane!(l::Paddusb, 8),
        M::Vpaddusw => lane!(l::Paddusw, 16),
        M::Vpsubb => lane!(l::Psubb, 8),
        M::Vpsubw => lane!(l::Psubw, 16),
        M::Vpsubd => lane!(l::Psubd, 32),
        M::Vpsubq => lane!(l::Psubq, 64),
        M::Vpsubsb => lane!(l::Psubsb, 8),
        M::Vpsubsw => lane!(l::Psubsw, 16),
        M::Vpsubusb => lane!(l::Psubusb, 8),
        M::Vpsubusw => lane!(l::Psubusw, 16),
        M::Vpmullw => lane!(l::Pmullw, 16),
        M::Vpmulld => lane!(l::Pmulld, 32),
        M::Vpmullq => vector!(Mull<64>),
        M::Vpmulhw => lane!(l::Pmulhw, 16),
        M::Vpmulhuw => lane!(l::Pmulhuw, 16),
        M::Vpmulhrsw => lane!(l::Pmulhrsw, 16),
        M::Vpmuludq => lane!(l::Pmuludq, 64),
        M::Vpmuldq => lane!(l::Pmuldq, 64),
        M::Vpmaddwd => whole!(l::Pmaddwd, 32),
        M::Vpmaddubsw => whole!(l::Pmaddubsw, 16),
        M::Vpavgb => lane!(l::Pavgb, 8),
        M::Vpavgw => lane!(l::Pavgw, 16),
        M::Vpsadbw => whole!(l::Psadbw, 64),
        M::Vdbpsadbw => vector!(Dbpsadbw),
        M::Vpabsb => lane!(l::Pabsb, 8),
        M::Vpabsw => lane!(l::Pabsw, 16),
        M::Vpabsd => lane!(l::Pabsd, 32),
        M::Vpabsq => vector!(Abs<64>),
        M::Vpminsb => lane!(l::Pminsb, 8),
        M::Vpminsw => lane!(l::Pminsw, 16),
        M::Vpminsd => lane!(l::Pminsd, 32),
        M::Vpminsq => vector!(MinS<64>),
        M::Vpminub => lane!(l::Pminub, 8),
        M::Vpminuw => lane!(l::Pminuw, 16),
        M::Vpminud => lane!(l::Pminud, 32),
        M::Vpminuq => vector!(MinU<64>),
        M::Vpmaxsb => lane!(l::Pmaxsb, 8),
        M::Vpmaxsw => lane!(l::Pmaxsw, 16),
        M::Vpmaxsd => lane!(l::Pmaxsd, 32),
        M::Vpmaxsq => vector!(MaxS<64>),
        M::Vpmaxub => lane!(l::Pmaxub, 8),
        M::Vpmaxuw => lane!(l::Pmaxuw, 16),
        M::Vpmaxud => lane!(l::Pmaxud, 32),
        M::Vpmaxuq => vector!(MaxU<64>),
        M::Vpmadd52luq => vector!(Madd52Low),
        M::Vpmadd52huq => vector!(Madd52High),
        M::Vpdpbusd => vector!(Dpbusd),
        M::Vpdpbusds => vector!(Dpbusds),
        M::Vpdpwssd => vector!(Dpwssd),
        M::Vpdpwssds => vector!(Dpwssds),
        M::Vpopcntb => vector!(Popcnt<8>),
        M::Vpopcntw => vector!(Popcnt<16>),
        M::Vpopcntd => vector!(Popcnt<32>),
        M::Vpopcntq => vector!(Popcnt<64>),
        M::Vplzcntd => vector!(Lzcnt<32>),
        M::Vplzcntq => vector!(Lzcnt<64>),
        M::Vpconflictd => vector!(Conflict<32>),
        M::Vpconflictq => vector!(Conflict<64>),
        M::Vpandd => lane!(l::Pand, 32),
        M::Vpandq => lane!(l::Pand, 64),
        M::Vpandnd => lane!(l::Pandn, 32),
        M::Vpandnq => lane!(l::Pandn, 64),
        M::Vpord => lane!(l::Por, 32),
        M::Vporq => lane!(l::Por, 64),
        M::Vpxord => lane!(l::Pxor, 32),
        M::Vpxorq => lane!(l::Pxor, 64),
        M::Vpternlogd => vector!(Ternlog<32>),
        M::Vpternlogq => vector!(Ternlog<64>),
        M::Vpcmpeqb => test!(Cmp<8, false>, 0),
        M::Vpcmpeqw => test!(Cmp<16, false>, 0),
        M::Vpcmpeqd => test!(Cmp<32, false>, 0),
        M::Vpcmpeqq => test!(Cmp<64, false>, 0),
        M::Vpcmpgtb => test!(Cmp<8, true>, 6),
        M::Vpcmpgtw => test!(Cmp<16, true>, 6),
        M::Vpcmpgtd => test!(Cmp<32, true>, 6),
        M::Vpcmpgtq => test!(Cmp<64, true>, 6),
        M::Vpcmpb => pick!(compare, Cmp<8, true>),
        M::Vpcmpw => pick!(compare, Cmp<16, true>),
        M::Vpcmpd => pick!(compare, Cmp<32, true>),
        M::Vpcmpq => pick!(compare, Cmp<64, true>),
        M::Vpcmpub => pick!(compare, Cmp<8, false>),
        M::Vpcmpuw => pick!(compare, Cmp<16, false>),
        M::Vpcmpud => pick!(compare, Cmp<32, false>),
        M::Vpcmpuq => pick!(compare, Cmp<64, false>),
        M::Vptestmb => test!(Ptest<8>, 4),
        M::Vptestmw => test!(Ptest<16>, 4),
        M::Vptestmd => test!(Ptest<32>, 4),
        M::Vptestmq => test!(Ptest<64>, 4),
        M::Vptestnmb => test!(Ptest<8>, 0),
        M::Vptestnmw => test!(Ptest<16>, 0),
        M::Vptestnmd => test!(Ptest<32>, 0),
        M::Vptestnmq => test!(Ptest<64>, 0),
        M::Vpshufbitqmb => pick!(compare, Shufbit),
        M::Vpsllw => shifted!(l::Psllw, 16),
        M::Vpslld => shifted!(l::Pslld, 32),
        M::Vpsllq => shifted!(l::Psllq, 64),
        M::Vpsrlw => shifted!(l::Psrlw, 16),
        M::Vpsrld => shifted!(l::Psrld, 32),
        M::Vpsrlq => shifted!(l::Psrlq, 64),
        M::Vpsraw => shifted!(l::Psraw, 16),
        M::Vpsrad => shifted!(l::Psrad, 32),
        M::Vpsraq => shifted!(Psraq, 64),
        M::Vpslldq => whole!(Immediate<l::Pslldq>, 64),
        M::Vpsrldq => whole!(Immediate<l::Psrldq>, 64),
        M::Vpsllvw => vector!(Sllv<16>),
        M::Vpsllvd => vector!(Sllv<32>),
        M::Vpsllvq => vector!(Sllv<64>),
        M::Vpsrlvw => vector!(Srlv<16>),
        M::Vpsrlvd => vector!(Srlv<32>),
        M::Vpsrlvq => vector!(Srlv<64>),
        M::Vpsravw => vector!(Srav<16>),
        M::Vpsravd => vector!(Srav<32>),
        M::Vpsravq => vector!(Srav<64>),
        M::Vprold => vector!(Rol<32>),
        M::Vprolq => vector!(Rol<64>),
        M::Vprord => vector!(Ror<32>),
        M::Vprorq => vector!(Ror<64>),
        M::Vprolvd => vector!(Rolv<32>),
        M::Vprolvq => vector!(Rolv<64>),
        M::Vprorvd => vector!(Rorv<32>),
        M::Vprorvq => vector!(Rorv<64>),
        M::Vpshldw => vector!(Shld<16>),
        M::Vpshldd => vector!(Shld<32>),
        M::Vpshldq => vector!(Shld<64>),
        M::Vpshrdw => vector!(Shrd<16>),
        M::Vpshrdd => vector!(Shrd<32>),
        M::Vpshrdq => vector!(Shrd<64>),
        M::Vpshldvw => vector!(Shldv<16>),
        M::Vpshldvd => vector!(Shldv<32>),
        M::Vpshldvq => vector!(Shldv<64>),
        M::Vpshrdvw => vector!(Shrdv<16>),
        M::Vpshrdvd => vector!(Shrdv<32>),
        M::Vpshrdvq => vector!(Shrdv<64>),
        M::Vpacksswb => whole!(l::Packsswb, 8),
        M::Vpackssdw => whole!(l::Packssdw, 16),
        M::Vpackuswb => whole!(l::Packuswb, 8),
        M::Vpackusdw => whole!(l::Packusdw, 16),
        M::Vpunpcklbw => whole!(l::Punpcklbw, 8),
        M::Vpunpcklwd => whole!(l::Punpcklwd, 16),
        M::Vpunpckldq => whole!(l::Punpckldq, 32),
        M::Vpunpcklqdq => whole!(l::Punpcklqdq, 64),
        M::Vpunpckhbw => whole!(l::Punpckhbw, 8),
        M::Vpunpckhwd => whole!(l::Punpckhwd, 16),
        M::Vpunpckhdq => whole!(l::Punpckhdq, 32),
        M::Vpunpckhqdq => whole!(l::Punpckhqdq, 64),
        M::Vpshufd => whole!(l::Pshufd, 32),
        M::Vpshuflw => whole!(l::Pshuflw, 16),
        M::Vpshufhw => whole!(l::Pshufhw, 16),
        M::Vpshufb => whole!(l::Pshufb, 8),
        M::Vpalignr => whole!(l::Palignr, 8),
        M::Valignd => vector!(Align<32>),
        M::Valignq => vector!(Align<64>),
        M::Vpblendmb => pick!(blend; 8),
        M::Vpblendmw => pick!(blend; 16),
        M::Vpblendmd => pick!(blend; 32),
        M::Vpblendmq => pick!(blend; 64),
        M::Vpermb => vector!(Perm<8>),
        M::Vpermw => vector!(Perm<16>),
        M::Vpermd => vector!(Perm<32>),
        M::Vpermq if immediate => vector!(PermImm),
        M::Vpermq => vector!(Perm<64>),
        M::Vpermi2b => vector!(Permi2<8>),
        M::Vpermi2w => vector!(Permi2<16>),
        M::Vpermi2d => vector!(Permi2<32>),
        M::Vpermi2q => vector!(Permi2<64>),
        M::Vpermt2b => vector!(Permt2<8>),
        M::Vpermt2w => vector!(Permt2<16>),
        M::Vpermt2d => vector!(Permt2<32>),
        M::Vpermt2q => vector!(Permt2<64>),
        M::Vshufi32x4 => vector!(Shuf<32>),
        M::Vshufi64x2 => vector!(Shuf<64>),
        M::Vpcompressb => pick!(compress; 8),
        M::Vpcompressw => pick!(compress; 16),
        M::Vpcompressd => pick!(compress; 32),
        M::Vpcompressq => pick!(compress; 64),
        M::Vpexpandb => pick!(expand; 8),
        M::Vpexpandw => pick!(expand; 16),
        M::Vpexpandd => pick!(expand; 32),
        M::Vpexpandq => pick!(expand; 64),
        M::Vpmultishiftqb => vector!(Multishift),
        M::Vaesenc => whole!(l::Aesenc, 64),
        M::Vaesenclast => whole!(l::Aesenclast, 64),
        M::Vaesdec => whole!(l::Aesdec, 64),
        M::Vaesdeclast => whole!(l::Aesdeclast, 64),
        M::Vpclmulqdq => whole!(l::Pclmulqdq, 64),
        M::Vpgatherdd => gather::<D, 32, 32>,
        M::Vpgatherdq => gather::<D, 64, 32>,
        M::Vpgatherqd => gather::<D, 32, 64>,
        M::Vpgatherqq => gather::<D, 64, 64>,
        M::Vpscatterdd => scatter::<D, 32, 32>,
        M::Vpscatterdq => scatter::<D, 64, 32>,
        M::Vpscatterqd => scatter::<D, 32, 64>,
        M::Vpscatterqq => scatter::<D, 64, 64>,
        _ => return None,
    };
    Some((run, Flow::Next))
}
