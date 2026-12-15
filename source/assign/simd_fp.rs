use iced_x86::{EncodingKind, Instruction, Mnemonic as M, OpKind};

use crate::arch::cpu::ZERO_REGISTER;
use crate::assign::operand::{slot, vector_slot, width};
use crate::assign::Flow;
use crate::engine::block::{Handler, Op};
use crate::interpret::simd::fp::arith::*;
use crate::interpret::simd::fp::convert::*;
use crate::interpret::simd::fp::transfer::*;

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
    let encoding = instruction.encoding();
    let vex = encoding == EncodingKind::VEX;
    if !vex && encoding != EncodingKind::Legacy {
        return None;
    }
    let mnemonic = instruction.mnemonic();
    let mut registers = [ZERO_REGISTER; 4];
    let (mut operands, mut wide, mut mem) = (0, false, false);
    for index in 0..instruction.op_count() {
        match instruction.op_kind(index) {
            OpKind::Register => {
                let register = instruction.op_register(index);
                registers[index as usize] = match vector_slot(register) {
                    Some((number, ymm)) => {
                        wide |= ymm;
                        number
                    }
                    None => slot(register)?,
                };
            }
            OpKind::Memory => mem = true,
            _ => continue,
        }
        operands += 1;
    }
    if operands == 0 && !matches!(mnemonic, M::Vzeroupper | M::Vzeroall) {
        return None;
    }
    wide |= mem && instruction.memory_size().size() == 32;
    let store = instruction.op0_kind() == OpKind::Memory;
    let rm = if vex { operands.clamp(2, 3) - 1 } else { 1 };
    op.first = registers[0];
    op.second = registers[usize::from(vex && operands >= 3)];
    op.third = registers[rm];
    op.extra = if vex && operands == 4 {
        registers[3]
    } else {
        0
    };
    op.immediate = u64::from(instruction.immediate8());
    if !vex && matches!(mnemonic, M::Cmpps | M::Cmppd | M::Cmpss | M::Cmpsd) {
        op.immediate &= 7;
    }

    macro_rules! pick {
        ($name:ident [$($done:tt)*]) => {
            $name::<D $($done)*> as Handler<D>
        };
        ($name:ident [$($done:tt)*] $flag:expr $(, $rest:expr)*) => {
            if $flag {
                pick!($name [$($done)*, true] $($rest),*)
            } else {
                pick!($name [$($done)*, false] $($rest),*)
            }
        };
    }
    macro_rules! form {
        ($name:ident [$($k:tt)*] $legacy:literal $aligned:literal) => {
            match (vex, wide, mem) {
                (false, _, false) => $name::<D $($k)*, false, false, false, false> as Handler<D>,
                (false, _, true) => $name::<D $($k)*, false, false, true, $legacy>,
                (true, false, false) => $name::<D $($k)*, true, false, false, false>,
                (true, false, true) => $name::<D $($k)*, true, false, true, $aligned>,
                (true, true, false) => $name::<D $($k)*, true, true, false, false>,
                (true, true, true) => $name::<D $($k)*, true, true, true, $aligned>,
            }
        };
    }
    macro_rules! packed {
        ($t:ty, $k:ident) => {
            form!(packed [, $t, $k] true false)
        };
    }
    macro_rules! scalar {
        ($t:ty, $k:ident) => {
            pick!(scalar [, $t, $k] vex, mem)
        };
    }

    let quad = |index: u32| width(instruction, index) == 64;
    let handler = match mnemonic {
        M::Vzeroupper => zero::<D, false> as Handler<D>,
        M::Vzeroall => zero::<D, true>,

        M::Movaps | M::Vmovaps | M::Movapd | M::Vmovapd if store => {
            pick!(store_vector [, true] vex, wide)
        }
        M::Movntps | M::Vmovntps | M::Movntpd | M::Vmovntpd => {
            pick!(store_vector [, true] vex, wide)
        }
        M::Movups | M::Vmovups | M::Movupd | M::Vmovupd if store => {
            pick!(store_vector [, false] vex, wide)
        }
        M::Movaps | M::Vmovaps | M::Movapd | M::Vmovapd => form!(packed [, u32, MOV] true true),
        M::Movups | M::Vmovups | M::Movupd | M::Vmovupd => form!(packed [, u32, MOV] false false),
        M::Movss | M::Vmovss if store => pick!(extract [, u32] vex, mem),
        M::Movsd | M::Vmovsd | M::Movlps | M::Vmovlps | M::Movlpd | M::Vmovlpd if store => {
            pick!(extract [, u64] vex, mem)
        }
        M::Movhps | M::Vmovhps | M::Movhpd | M::Vmovhpd if store => {
            op.immediate = 1;
            pick!(extract [, u64] vex, mem)
        }
        M::Extractps | M::Vextractps => pick!(extract [, u32] vex, mem),
        M::Movss | M::Vmovss if mem => pick!(load_scalar [, u32] vex),
        M::Movsd | M::Vmovsd if mem => pick!(load_scalar [, u64] vex),
        M::Movss | M::Vmovss => scalar!(u32, MOV),
        M::Movsd | M::Vmovsd | M::Movlps | M::Vmovlps | M::Movlpd | M::Vmovlpd => {
            scalar!(u64, MOV)
        }
        M::Movhps | M::Vmovhps | M::Movhpd | M::Vmovhpd => pick!(load_high [] vex),
        M::Movlhps | M::Vmovlhps => packed!(u64, MOVLH),
        M::Movhlps | M::Vmovhlps => packed!(u64, MOVHL),
        M::Movsldup | M::Vmovsldup => packed!(u32, EVEN),
        M::Movshdup | M::Vmovshdup => packed!(u32, ODD),
        M::Movddup | M::Vmovddup if wide => packed!(u64, EVEN),
        M::Movddup | M::Vmovddup => pick!(widen [, DUP, false] vex, mem),
        M::Movmskps | M::Vmovmskps => pick!(movmsk [, u32] vex, wide),
        M::Movmskpd | M::Vmovmskpd => pick!(movmsk [, u64] vex, wide),
        M::Vmaskmovps if store => pick!(mask_store [, u32] wide),
        M::Vmaskmovpd if store => pick!(mask_store [, u64] wide),
        M::Vmaskmovps => pick!(mask_load [, u32] wide),
        M::Vmaskmovpd => pick!(mask_load [, u64] wide),
        M::Vbroadcastss => pick!(broadcast [, u32] wide, mem),
        M::Vbroadcastsd => pick!(broadcast [, u64, true] mem),
        M::Vbroadcastf128 => broadcast128::<D>,

        M::Addps | M::Vaddps => packed!(u32, ADD),
        M::Addpd | M::Vaddpd => packed!(u64, ADD),
        M::Addss | M::Vaddss => scalar!(u32, ADD),
        M::Addsd | M::Vaddsd => scalar!(u64, ADD),
        M::Subps | M::Vsubps => packed!(u32, SUB),
        M::Subpd | M::Vsubpd => packed!(u64, SUB),
        M::Subss | M::Vsubss => scalar!(u32, SUB),
        M::Subsd | M::Vsubsd => scalar!(u64, SUB),
        M::Mulps | M::Vmulps => packed!(u32, MUL),
        M::Mulpd | M::Vmulpd => packed!(u64, MUL),
        M::Mulss | M::Vmulss => scalar!(u32, MUL),
        M::Mulsd | M::Vmulsd => scalar!(u64, MUL),
        M::Divps | M::Vdivps => packed!(u32, DIV),
        M::Divpd | M::Vdivpd => packed!(u64, DIV),
        M::Divss | M::Vdivss => scalar!(u32, DIV),
        M::Divsd | M::Vdivsd => scalar!(u64, DIV),
        M::Minps | M::Vminps => packed!(u32, MIN),
        M::Minpd | M::Vminpd => packed!(u64, MIN),
        M::Minss | M::Vminss => scalar!(u32, MIN),
        M::Minsd | M::Vminsd => scalar!(u64, MIN),
        M::Maxps | M::Vmaxps => packed!(u32, MAX),
        M::Maxpd | M::Vmaxpd => packed!(u64, MAX),
        M::Maxss | M::Vmaxss => scalar!(u32, MAX),
        M::Maxsd | M::Vmaxsd => scalar!(u64, MAX),
        M::Sqrtps | M::Vsqrtps => packed!(u32, SQRT),
        M::Sqrtpd | M::Vsqrtpd => packed!(u64, SQRT),
        M::Sqrtss | M::Vsqrtss => scalar!(u32, SQRT),
        M::Sqrtsd | M::Vsqrtsd => scalar!(u64, SQRT),
        M::Rcpps | M::Vrcpps => packed!(u32, RCP),
        M::Rcpss | M::Vrcpss => scalar!(u32, RCP),
        M::Rsqrtps | M::Vrsqrtps => packed!(u32, RSQRT),
        M::Rsqrtss | M::Vrsqrtss => scalar!(u32, RSQRT),
        M::Roundps | M::Vroundps => packed!(u32, ROUND),
        M::Roundpd | M::Vroundpd => packed!(u64, ROUND),
        M::Roundss | M::Vroundss => scalar!(u32, ROUND),
        M::Roundsd | M::Vroundsd => scalar!(u64, ROUND),
        M::Cmpps | M::Vcmpps => packed!(u32, CMP),
        M::Cmppd | M::Vcmppd => packed!(u64, CMP),
        M::Cmpss | M::Vcmpss => scalar!(u32, CMP),
        M::Cmpsd | M::Vcmpsd => scalar!(u64, CMP),
        M::Andps | M::Vandps | M::Andpd | M::Vandpd => packed!(u32, AND),
        M::Andnps | M::Vandnps | M::Andnpd | M::Vandnpd => packed!(u32, ANDN),
        M::Orps | M::Vorps | M::Orpd | M::Vorpd => packed!(u32, OR),
        M::Xorps | M::Vxorps | M::Xorpd | M::Vxorpd => packed!(u32, XOR),
        M::Haddps | M::Vhaddps => packed!(u32, HADD),
        M::Haddpd | M::Vhaddpd => packed!(u64, HADD),
        M::Hsubps | M::Vhsubps => packed!(u32, HSUB),
        M::Hsubpd | M::Vhsubpd => packed!(u64, HSUB),
        M::Addsubps | M::Vaddsubps => packed!(u32, ADDSUB),
        M::Addsubpd | M::Vaddsubpd => packed!(u64, ADDSUB),
        M::Dpps | M::Vdpps => form!(dot [, u32] true false),
        M::Dppd | M::Vdppd => form!(dot [, u64] true false),

        M::Comiss | M::Vcomiss => pick!(comi [, u32, true] vex, mem),
        M::Comisd | M::Vcomisd => pick!(comi [, u64, true] vex, mem),
        M::Ucomiss | M::Vucomiss => pick!(comi [, u32, false] vex, mem),
        M::Ucomisd | M::Vucomisd => pick!(comi [, u64, false] vex, mem),
        M::Vtestps => pick!(test [, u32] wide, mem),
        M::Vtestpd => pick!(test [, u64] wide, mem),

        M::Cvtps2pd | M::Vcvtps2pd => pick!(widen [, PS2PD] wide, vex, mem),
        M::Cvtdq2pd | M::Vcvtdq2pd => pick!(widen [, DQ2PD] wide, vex, mem),
        M::Vcvtph2ps => pick!(widen [, PH2PS] wide, vex, mem),
        M::Cvtpd2ps | M::Vcvtpd2ps => form!(narrow [, PD2PS] true false),
        M::Cvtpd2dq | M::Vcvtpd2dq => form!(narrow [, PD2DQ] true false),
        M::Cvttpd2dq | M::Vcvttpd2dq => form!(narrow [, TPD2DQ] true false),
        M::Vcvtps2ph => pick!(to_half [] wide, mem),
        M::Cvtdq2ps | M::Vcvtdq2ps => packed!(u32, CVTDQ),
        M::Cvtps2dq | M::Vcvtps2dq => packed!(u32, CVT),
        M::Cvttps2dq | M::Vcvttps2dq => packed!(u32, CVTT),
        M::Cvtss2sd | M::Vcvtss2sd => pick!(cvt_scalar [, false] vex, mem),
        M::Cvtsd2ss | M::Vcvtsd2ss => pick!(cvt_scalar [, true] vex, mem),
        M::Cvtsi2ss | M::Vcvtsi2ss => pick!(from_int [, u32] quad(rm as u32), vex, mem),
        M::Cvtsi2sd | M::Vcvtsi2sd => pick!(from_int [, u64] quad(rm as u32), vex, mem),
        M::Cvtss2si | M::Vcvtss2si => pick!(to_int [, u32, false] quad(0), vex, mem),
        M::Cvttss2si | M::Vcvttss2si => pick!(to_int [, u32, true] quad(0), vex, mem),
        M::Cvtsd2si | M::Vcvtsd2si => pick!(to_int [, u64, false] quad(0), vex, mem),
        M::Cvttsd2si | M::Vcvttsd2si => pick!(to_int [, u64, true] quad(0), vex, mem),

        M::Unpcklps | M::Vunpcklps => packed!(u32, UNPCKL),
        M::Unpcklpd | M::Vunpcklpd => packed!(u64, UNPCKL),
        M::Unpckhps | M::Vunpckhps => packed!(u32, UNPCKH),
        M::Unpckhpd | M::Vunpckhpd => packed!(u64, UNPCKH),
        M::Shufps | M::Vshufps => packed!(u32, SHUF),
        M::Shufpd | M::Vshufpd => packed!(u64, SHUF),
        M::Blendps | M::Vblendps => packed!(u32, BLEND),
        M::Blendpd | M::Vblendpd => packed!(u64, BLEND),
        M::Blendvps | M::Vblendvps => packed!(u32, BLENDV),
        M::Blendvpd | M::Vblendvpd => packed!(u64, BLENDV),
        M::Vpermilps if operands == 2 => packed!(u32, PERMIL),
        M::Vpermilpd if operands == 2 => packed!(u64, PERMIL),
        M::Vpermilps => packed!(u32, PERMILV),
        M::Vpermilpd => packed!(u64, PERMILV),
        M::Insertps | M::Vinsertps => pick!(insert_ps [] vex, mem),
        M::Vinsertf128 => pick!(insert128 [] mem),
        M::Vextractf128 => pick!(extract128 [] mem),
        M::Vperm2f128 => pick!(permute [, PERM2F128] mem),
        M::Vpermps => pick!(permute [, PERMPS] mem),
        M::Vpermpd => pick!(permute [, PERMPD] mem),

        M::Vgatherdps | M::Vgatherdpd | M::Vgatherqps | M::Vgatherqpd => {
            let quad = matches!(mnemonic, M::Vgatherqps | M::Vgatherqpd);
            let double = matches!(mnemonic, M::Vgatherdpd | M::Vgatherqpd);
            let indices = instruction.memory_index().size() >> (2 + usize::from(quad));
            let elements = instruction.op_register(0).size() >> (2 + usize::from(double));
            op.extra = indices.min(elements) as u8;
            if double {
                pick!(gather [, u64] quad)
            } else {
                pick!(gather [, u32] quad)
            }
        }

        _ => {
            let (kind, order, double, scalar) = fused(mnemonic)?;
            op.extra = order << 4 | kind;
            if double {
                pick!(fma [, u64] scalar, wide, mem)
            } else {
                pick!(fma [, u32] scalar, wide, mem)
            }
        }
    };
    Some((handler, Flow::Next))
}
