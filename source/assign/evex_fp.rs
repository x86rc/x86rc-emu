use std::mem::size_of;

use iced_x86::{EncodingKind, Instruction, MemorySize, Mnemonic as M, OpKind};

use crate::arch::cpu::ZERO_REGISTER;
use crate::assign::operand::{evex_vector_slot, k_slot, pack_evex, slot};
use crate::assign::Flow;
use crate::engine::block::{Handler, Op};
use crate::interpret::simd::evex_fp::convert::*;
use crate::interpret::simd::evex_fp::transfer::*;
use crate::interpret::simd::evex_fp::*;
use crate::interpret::simd::fp::arith::{MADD, MADDSUB, MSUB, MSUBADD, NMADD, NMSUB};

fn fused(mnemonic: M) -> Option<(u8, u8, bool, bool)> {
    macro_rules! fused {
        ($($kind:ident $double:literal $scalar:literal: $a:ident $b:ident $c:ident;)*) => {
            match mnemonic {
                $(
                    M::$a => Some(($kind, 0, $double, $scalar)),
                    M::$b => Some(($kind, 1, $double, $scalar)),
                    M::$c => Some(($kind, 2, $double, $scalar)),
                )*
                _ => None,
            }
        };
    }
    fused! {
        MADD false false: Vfmadd132ps Vfmadd213ps Vfmadd231ps;
        MADD true false: Vfmadd132pd Vfmadd213pd Vfmadd231pd;
        MADD false true: Vfmadd132ss Vfmadd213ss Vfmadd231ss;
        MADD true true: Vfmadd132sd Vfmadd213sd Vfmadd231sd;
        MSUB false false: Vfmsub132ps Vfmsub213ps Vfmsub231ps;
        MSUB true false: Vfmsub132pd Vfmsub213pd Vfmsub231pd;
        MSUB false true: Vfmsub132ss Vfmsub213ss Vfmsub231ss;
        MSUB true true: Vfmsub132sd Vfmsub213sd Vfmsub231sd;
        NMADD false false: Vfnmadd132ps Vfnmadd213ps Vfnmadd231ps;
        NMADD true false: Vfnmadd132pd Vfnmadd213pd Vfnmadd231pd;
        NMADD false true: Vfnmadd132ss Vfnmadd213ss Vfnmadd231ss;
        NMADD true true: Vfnmadd132sd Vfnmadd213sd Vfnmadd231sd;
        NMSUB false false: Vfnmsub132ps Vfnmsub213ps Vfnmsub231ps;
        NMSUB true false: Vfnmsub132pd Vfnmsub213pd Vfnmsub231pd;
        NMSUB false true: Vfnmsub132ss Vfnmsub213ss Vfnmsub231ss;
        NMSUB true true: Vfnmsub132sd Vfnmsub213sd Vfnmsub231sd;
        MADDSUB false false: Vfmaddsub132ps Vfmaddsub213ps Vfmaddsub231ps;
        MADDSUB true false: Vfmaddsub132pd Vfmaddsub213pd Vfmaddsub231pd;
        MSUBADD false false: Vfmsubadd132ps Vfmsubadd213ps Vfmsubadd231ps;
        MSUBADD true false: Vfmsubadd132pd Vfmsubadd213pd Vfmsubadd231pd;
    }
}

pub(super) fn assign<D>(
    instruction: &Instruction,
    _bits: u32,
    op: &mut Op<D>,
) -> Option<(Handler<D>, Flow)> {
    if instruction.encoding() != EncodingKind::EVEX {
        return None;
    }
    let mnemonic = instruction.mnemonic();
    let (mut registers, mut count, mut in_memory) = ([ZERO_REGISTER; 4], 0, false);
    for index in 0..instruction.op_count() {
        let value = match instruction.op_kind(index) {
            OpKind::Register => {
                let register = instruction.op_register(index);
                evex_vector_slot(register)
                    .map(|(number, _)| number)
                    .or_else(|| k_slot(register))
                    .or_else(|| slot(register))?
            }
            OpKind::Memory => {
                in_memory = true;
                ZERO_REGISTER
            }
            _ => continue,
        };
        *registers.get_mut(count)? = value;
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let store = instruction.op0_kind() == OpKind::Memory;
    let imm = u64::from(instruction.immediate8());
    let (mut extra, mut immediate) = (op.extra, imm);
    let bytes = |index: u32| match instruction.op_kind(index) {
        OpKind::Register => instruction.op_register(index).size(),
        OpKind::Memory if instruction.is_broadcast() => {
            let size = instruction.memory_size() as u32;
            if size >= MemorySize::Broadcast512_Int16 as u32 {
                64
            } else if size >= MemorySize::Broadcast256_Int16 as u32 {
                32
            } else {
                16
            }
        }
        OpKind::Memory => instruction.memory_size().size(),
        _ => 0,
    };
    let (dst, src) = (bytes(0), bytes(count as u32 - 1));

    macro_rules! mem {
        ($name:ident [$($k:tt)*]) => {
            if in_memory {
                $name::<D $($k)*, true> as Handler<D>
            } else {
                $name::<D $($k)*, false> as Handler<D>
            }
        };
    }
    macro_rules! packed {
        ($t:ty, $op:ident) => {{
            extra = (dst / size_of::<$t>()) as u8;
            mem!(packed [, $t, $op])
        }};
        ($t:ty, $op:ident, $aux:expr) => {{
            immediate |= ($aux as u64) << 8;
            packed!($t, $op)
        }};
    }
    macro_rules! scalar {
        ($t:ty, $op:ident) => {
            mem!(scalar [, $t, $op])
        };
    }
    macro_rules! store {
        ($t:ty, $aligned:literal, $count:expr, $start:expr) => {
            store!($t, $aligned, $count, $start, true)
        };
        ($t:ty, $aligned:literal, $count:expr, $start:expr, $suppress:literal) => {{
            extra = ($count) as u8;
            immediate = ($start) as u64;
            store_vector::<D, { size_of::<$t>() }, $aligned, $suppress> as Handler<D>
        }};
    }
    macro_rules! compare {
        ($t:ty, $class:literal, $count:expr) => {{
            extra = ($count) as u8;
            mem!(compare [, $t, $class])
        }};
    }
    macro_rules! insert {
        ($t:ty, $chunk:literal) => {{
            immediate = imm & (dst / ($chunk * size_of::<$t>()) - 1) as u64;
            packed!($t, INSERT, $chunk)
        }};
    }
    macro_rules! extract {
        ($t:ty, $chunk:literal) => {{
            let chunk = imm & (src / ($chunk * size_of::<$t>()) - 1) as u64;
            if store {
                store!($t, false, $chunk, chunk * $chunk, false)
            } else {
                extra = $chunk;
                immediate = chunk;
                packed::<D, $t, EXTRACT, false> as Handler<D>
            }
        }};
    }
    macro_rules! convert {
        ($from:ident, $to:ident) => {
            convert!($from, $to, false)
        };
        ($from:ident, $to:ident, $trunc:literal) => {{
            extra = if $from == PAIR {
                dst / 2
            } else if size($from) > size($to) {
                src / size($from)
            } else {
                dst / size($to)
            } as u8;
            mem!(convert [, $from, $to, $trunc])
        }};
    }
    macro_rules! from_int {
        ($narrow:ident, $wide:ident, $to:ident) => {
            if src == 8 {
                mem!(scalar_convert [, $wide, $to])
            } else {
                mem!(scalar_convert [, $narrow, $to])
            }
        };
    }
    macro_rules! to_int {
        ($from:ident, $narrow:ident, $wide:ident, $trunc:literal) => {
            if dst == 8 {
                mem!(to_gpr [, $from, $wide, $trunc])
            } else {
                mem!(to_gpr [, $from, $narrow, $trunc])
            }
        };
    }
    macro_rules! scatter {
        ($size:literal, $quad:literal) => {{
            let index = instruction.memory_index().size() / if $quad { 8 } else { 4 };
            extra = index.min(if store { src } else { dst } / $size) as u8;
            if store {
                scatter::<D, $size, $quad> as Handler<D>
            } else {
                gather::<D, $size, $quad> as Handler<D>
            }
        }};
    }

    let handler = match mnemonic {
        M::Vmovaps | M::Vmovntps if store => store!(u32, true, src / 4, 0),
        M::Vmovapd | M::Vmovntpd if store => store!(u64, true, src / 8, 0),
        M::Vmovups if store => store!(u32, false, src / 4, 0),
        M::Vmovupd if store => store!(u64, false, src / 8, 0),
        M::Vmovss if store => store!(u32, false, 1, 0),
        M::Vmovsd | M::Vmovlps | M::Vmovlpd if store => store!(u64, false, 1, 0),
        M::Vmovhps | M::Vmovhpd if store => store!(u64, false, 1, 1),
        M::Vextractps if store => store!(u32, false, 1, imm & 3),
        M::Vextractps => extract_gpr::<D>,
        M::Vmovaps => packed!(u32, MOVA),
        M::Vmovapd => packed!(u64, MOVA),
        M::Vmovups => packed!(u32, MOV),
        M::Vmovupd => packed!(u64, MOV),
        M::Vmovss => scalar!(u32, MOV),
        M::Vmovsd => scalar!(u64, MOV),
        M::Vmovlps | M::Vmovlpd => half::<D, false, true>,
        M::Vmovhps | M::Vmovhpd => half::<D, true, true>,
        M::Vmovlhps => half::<D, true, false>,
        M::Vmovhlps => half::<D, false, false>,
        M::Vmovsldup => packed!(u32, SLDUP),
        M::Vmovshdup => packed!(u32, SHDUP),
        M::Vmovddup => packed!(u64, DDUP),
        M::Vbroadcastss => packed!(u32, BCAST, 1),
        M::Vbroadcastsd => packed!(u64, BCAST, 1),
        M::Vbroadcastf32x2 => packed!(u32, BCAST, 2),
        M::Vbroadcastf32x4 => packed!(u32, BCAST, 4),
        M::Vbroadcastf64x2 => packed!(u64, BCAST, 2),
        M::Vbroadcastf32x8 => packed!(u32, BCAST, 8),
        M::Vbroadcastf64x4 => packed!(u64, BCAST, 4),
        M::Vinsertps => mem!(insert_ps []),
        M::Vinsertf32x4 => insert!(u32, 4),
        M::Vinsertf64x2 => insert!(u64, 2),
        M::Vinsertf32x8 => insert!(u32, 8),
        M::Vinsertf64x4 => insert!(u64, 4),
        M::Vextractf32x4 => extract!(u32, 4),
        M::Vextractf64x2 => extract!(u64, 2),
        M::Vextractf32x8 => extract!(u32, 8),
        M::Vextractf64x4 => extract!(u64, 4),
        M::Vcompressps => {
            extra = (src / 4) as u8;
            mem!(compress [, 4])
        }
        M::Vcompresspd => {
            extra = (src / 8) as u8;
            mem!(compress [, 8])
        }
        M::Vexpandps => {
            extra = (dst / 4) as u8;
            mem!(expand [, 4])
        }
        M::Vexpandpd => {
            extra = (dst / 8) as u8;
            mem!(expand [, 8])
        }

        M::Vaddps => packed!(u32, ADD),
        M::Vaddpd => packed!(u64, ADD),
        M::Vaddss => scalar!(u32, ADD),
        M::Vaddsd => scalar!(u64, ADD),
        M::Vsubps => packed!(u32, SUB),
        M::Vsubpd => packed!(u64, SUB),
        M::Vsubss => scalar!(u32, SUB),
        M::Vsubsd => scalar!(u64, SUB),
        M::Vmulps => packed!(u32, MUL),
        M::Vmulpd => packed!(u64, MUL),
        M::Vmulss => scalar!(u32, MUL),
        M::Vmulsd => scalar!(u64, MUL),
        M::Vdivps => packed!(u32, DIV),
        M::Vdivpd => packed!(u64, DIV),
        M::Vdivss => scalar!(u32, DIV),
        M::Vdivsd => scalar!(u64, DIV),
        M::Vminps => packed!(u32, MIN),
        M::Vminpd => packed!(u64, MIN),
        M::Vminss => scalar!(u32, MIN),
        M::Vminsd => scalar!(u64, MIN),
        M::Vmaxps => packed!(u32, MAX),
        M::Vmaxpd => packed!(u64, MAX),
        M::Vmaxss => scalar!(u32, MAX),
        M::Vmaxsd => scalar!(u64, MAX),
        M::Vsqrtps => packed!(u32, SQRT),
        M::Vsqrtpd => packed!(u64, SQRT),
        M::Vsqrtss => scalar!(u32, SQRT),
        M::Vsqrtsd => scalar!(u64, SQRT),
        M::Vandps => packed!(u32, AND),
        M::Vandpd => packed!(u64, AND),
        M::Vandnps => packed!(u32, ANDN),
        M::Vandnpd => packed!(u64, ANDN),
        M::Vorps => packed!(u32, OR),
        M::Vorpd => packed!(u64, OR),
        M::Vxorps => packed!(u32, XOR),
        M::Vxorpd => packed!(u64, XOR),
        M::Vrcp14ps => packed!(u32, RCP14),
        M::Vrcp14pd => packed!(u64, RCP14),
        M::Vrcp14ss => scalar!(u32, RCP14),
        M::Vrcp14sd => scalar!(u64, RCP14),
        M::Vrsqrt14ps => packed!(u32, RSQRT14),
        M::Vrsqrt14pd => packed!(u64, RSQRT14),
        M::Vrsqrt14ss => scalar!(u32, RSQRT14),
        M::Vrsqrt14sd => scalar!(u64, RSQRT14),
        M::Vscalefps => packed!(u32, SCALEF),
        M::Vscalefpd => packed!(u64, SCALEF),
        M::Vscalefss => scalar!(u32, SCALEF),
        M::Vscalefsd => scalar!(u64, SCALEF),
        M::Vgetexpps => packed!(u32, GETEXP),
        M::Vgetexppd => packed!(u64, GETEXP),
        M::Vgetexpss => scalar!(u32, GETEXP),
        M::Vgetexpsd => scalar!(u64, GETEXP),
        M::Vgetmantps => packed!(u32, GETMANT),
        M::Vgetmantpd => packed!(u64, GETMANT),
        M::Vgetmantss => scalar!(u32, GETMANT),
        M::Vgetmantsd => scalar!(u64, GETMANT),
        M::Vrndscaleps => packed!(u32, RNDSCALE),
        M::Vrndscalepd => packed!(u64, RNDSCALE),
        M::Vrndscaless => scalar!(u32, RNDSCALE),
        M::Vrndscalesd => scalar!(u64, RNDSCALE),
        M::Vreduceps => packed!(u32, REDUCE),
        M::Vreducepd => packed!(u64, REDUCE),
        M::Vreducess => scalar!(u32, REDUCE),
        M::Vreducesd => scalar!(u64, REDUCE),
        M::Vrangeps => packed!(u32, RANGE),
        M::Vrangepd => packed!(u64, RANGE),
        M::Vrangess => scalar!(u32, RANGE),
        M::Vrangesd => scalar!(u64, RANGE),
        M::Vfixupimmps => packed!(u32, FIXUPIMM),
        M::Vfixupimmpd => packed!(u64, FIXUPIMM),
        M::Vfixupimmss => scalar!(u32, FIXUPIMM),
        M::Vfixupimmsd => scalar!(u64, FIXUPIMM),

        M::Vcmpps => compare!(u32, false, bytes(1) / 4),
        M::Vcmppd => compare!(u64, false, bytes(1) / 8),
        M::Vcmpss => compare!(u32, false, 1),
        M::Vcmpsd => compare!(u64, false, 1),
        M::Vfpclassps => compare!(u32, true, src / 4),
        M::Vfpclasspd => compare!(u64, true, src / 8),
        M::Vfpclassss => compare!(u32, true, 1),
        M::Vfpclasssd => compare!(u64, true, 1),
        M::Vcomiss => mem!(comi [, u32, true]),
        M::Vcomisd => mem!(comi [, u64, true]),
        M::Vucomiss => mem!(comi [, u32, false]),
        M::Vucomisd => mem!(comi [, u64, false]),

        M::Vcvtps2pd => convert!(F32, F64),
        M::Vcvtpd2ps => convert!(F64, F32),
        M::Vcvtdq2ps => convert!(I32, F32),
        M::Vcvtudq2ps => convert!(U32, F32),
        M::Vcvtdq2pd => convert!(I32, F64),
        M::Vcvtudq2pd => convert!(U32, F64),
        M::Vcvtqq2ps => convert!(I64, F32),
        M::Vcvtuqq2ps => convert!(U64, F32),
        M::Vcvtqq2pd => convert!(I64, F64),
        M::Vcvtuqq2pd => convert!(U64, F64),
        M::Vcvtps2dq => convert!(F32, I32),
        M::Vcvttps2dq => convert!(F32, I32, true),
        M::Vcvtps2udq => convert!(F32, U32),
        M::Vcvttps2udq => convert!(F32, U32, true),
        M::Vcvtps2qq => convert!(F32, I64),
        M::Vcvttps2qq => convert!(F32, I64, true),
        M::Vcvtps2uqq => convert!(F32, U64),
        M::Vcvttps2uqq => convert!(F32, U64, true),
        M::Vcvtpd2dq => convert!(F64, I32),
        M::Vcvttpd2dq => convert!(F64, I32, true),
        M::Vcvtpd2udq => convert!(F64, U32),
        M::Vcvttpd2udq => convert!(F64, U32, true),
        M::Vcvtpd2qq => convert!(F64, I64),
        M::Vcvttpd2qq => convert!(F64, I64, true),
        M::Vcvtpd2uqq => convert!(F64, U64),
        M::Vcvttpd2uqq => convert!(F64, U64, true),
        M::Vcvtph2ps => convert!(F16, F32),
        M::Vcvtps2ph if store => {
            extra = (src / 4) as u8;
            half_store::<D>
        }
        M::Vcvtps2ph => convert!(F32, F16),
        M::Vcvtneps2bf16 => convert!(F32, BF16),
        M::Vcvtne2ps2bf16 => convert!(PAIR, BF16),
        M::Vdpbf16ps => packed!(u32, DPBF16),
        M::Vcvtss2sd => mem!(scalar_convert [, F32, F64]),
        M::Vcvtsd2ss => mem!(scalar_convert [, F64, F32]),
        M::Vcvtsi2ss => from_int!(I32, I64, F32),
        M::Vcvtsi2sd => from_int!(I32, I64, F64),
        M::Vcvtusi2ss => from_int!(U32, U64, F32),
        M::Vcvtusi2sd => from_int!(U32, U64, F64),
        M::Vcvtss2si => to_int!(F32, I32, I64, false),
        M::Vcvttss2si => to_int!(F32, I32, I64, true),
        M::Vcvtsd2si => to_int!(F64, I32, I64, false),
        M::Vcvttsd2si => to_int!(F64, I32, I64, true),
        M::Vcvtss2usi => to_int!(F32, U32, U64, false),
        M::Vcvttss2usi => to_int!(F32, U32, U64, true),
        M::Vcvtsd2usi => to_int!(F64, U32, U64, false),
        M::Vcvttsd2usi => to_int!(F64, U32, U64, true),

        M::Vshufps => packed!(u32, SHUF),
        M::Vshufpd => packed!(u64, SHUF),
        M::Vunpcklps => packed!(u32, UNPCKL),
        M::Vunpcklpd => packed!(u64, UNPCKL),
        M::Vunpckhps => packed!(u32, UNPCKH),
        M::Vunpckhpd => packed!(u64, UNPCKH),
        M::Vpermilps if count == 2 => packed!(u32, PERMIL),
        M::Vpermilpd if count == 2 => packed!(u64, PERMIL),
        M::Vpermilps => packed!(u32, PERMILV),
        M::Vpermilpd => packed!(u64, PERMILV),
        M::Vpermpd if count == 2 => packed!(u64, PERMQ),
        M::Vpermps => packed!(u32, PERM),
        M::Vpermpd => packed!(u64, PERM),
        M::Vpermi2ps => packed!(u32, PERMI2),
        M::Vpermi2pd => packed!(u64, PERMI2),
        M::Vpermt2ps => packed!(u32, PERMT2),
        M::Vpermt2pd => packed!(u64, PERMT2),
        M::Vshuff32x4 => packed!(u32, SHUFF),
        M::Vshuff64x2 => packed!(u64, SHUFF),
        M::Vblendmps => packed!(u32, BLENDM),
        M::Vblendmpd => packed!(u64, BLENDM),

        M::Vgatherdps | M::Vscatterdps => scatter!(4, false),
        M::Vgatherdpd | M::Vscatterdpd => scatter!(8, false),
        M::Vgatherqps | M::Vscatterqps => scatter!(4, true),
        M::Vgatherqpd | M::Vscatterqpd => scatter!(8, true),

        _ => {
            let (kind, order, double, scalar) = fused(mnemonic)?;
            immediate |= u64::from(order << 4 | kind) << 8;
            match (double, scalar) {
                (false, false) => packed!(u32, FMA),
                (true, false) => packed!(u64, FMA),
                (false, true) => scalar!(u32, FMA),
                (true, true) => scalar!(u64, FMA),
            }
        }
    };
    op.first = registers[0];
    op.second = registers[if count >= 3 { 1 } else { 0 }];
    op.third = registers[count - 1];
    op.evex = pack_evex(instruction);
    op.immediate = immediate;
    op.extra = extra;
    Some((handler, Flow::Next))
}
