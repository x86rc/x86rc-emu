use iced_x86::{EncodingKind, Instruction, MemorySize, Mnemonic as M, OpKind};

use crate::arch::cpu::{RDI, ZERO_REGISTER};
use crate::arch::flags;
use crate::assign::operand::{effective_segment, mm_slot, segment_index, slot, st_slot, xmm_slot};
use crate::assign::Flow;
use crate::engine::block::{Handler, Mem, Op};
use crate::interpret::operand::{W32, W64};
use crate::interpret::system::nothing;
use crate::interpret::x87::arithmetic::{binary, compare, examine, extract, remainder, unary};
use crate::interpret::x87::control::{
    clear, init, load_control, load_environment, store_control, store_environment, store_status,
};
use crate::interpret::x87::transcendental::trig;
use crate::interpret::x87::transfer::{
    conditional, constant, exchange, free, load, step, store, wait,
};
use crate::interpret::x87::{self as fpu, mmx, state};

macro_rules! bools {
    ($($name:ident)::+ [$($done:expr),*]) => {
        $($name)::+::<D $(, { $done })*> as Handler<D>
    };
    ($($name:ident)::+ [$($done:expr),*] $flag:expr $(, $rest:expr)*) => {
        if $flag {
            bools!($($name)::+ [$($done,)* true] $($rest),*)
        } else {
            bools!($($name)::+ [$($done,)* false] $($rest),*)
        }
    };
}

macro_rules! pick {
    ($place:expr, $name:ident, [$($kind:ident),*]) => {
        match $place {
            $(mmx::$kind => mmx::$name::<D, { mmx::$kind }> as Handler<D>,)*
            _ => return None,
        }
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
    let run = x87(instruction, op)
        .or_else(|| media(instruction, bits, op))
        .or_else(|| extended(instruction))?;
    Some((run, Flow::Next))
}

fn format(instruction: &Instruction) -> u8 {
    if instruction.op_count() == 0 || instruction.op_kind(0) != OpKind::Memory {
        return fpu::REG;
    }
    match instruction.memory_size() {
        MemorySize::Float32 => fpu::M32,
        MemorySize::Float64 => fpu::M64,
        MemorySize::Float80 => fpu::M80,
        MemorySize::Int16 => fpu::I16,
        MemorySize::Int32 => fpu::I32,
        MemorySize::Int64 => fpu::I64,
        MemorySize::Bcd => fpu::BCD,
        _ => fpu::REG,
    }
}

fn x87<D>(instruction: &Instruction, op: &mut Op<D>) -> Option<Handler<D>> {
    let st = |index: u32| {
        let register =
            index < instruction.op_count() && instruction.op_kind(index) == OpKind::Register;
        register
            .then(|| st_slot(instruction.op_register(index)))
            .flatten()
    };
    let mnemonic = instruction.mnemonic();
    let memory = instruction.op_count() > 0 && instruction.op_kind(0) == OpKind::Memory;
    let wide = matches!(
        instruction.memory_size(),
        MemorySize::FpuEnv28 | MemorySize::FpuState108
    );
    let mut format = format(instruction);
    let (mut first, mut second) = (0, 1);
    let run: Handler<D> = match mnemonic {
        M::Fadd
        | M::Faddp
        | M::Fiadd
        | M::Fsub
        | M::Fsubp
        | M::Fisub
        | M::Fsubr
        | M::Fsubrp
        | M::Fisubr
        | M::Fmul
        | M::Fmulp
        | M::Fimul
        | M::Fdiv
        | M::Fdivp
        | M::Fidiv
        | M::Fdivr
        | M::Fdivrp
        | M::Fidivr => {
            if !memory {
                (first, second) = (st(0)?, st(1)?);
            }
            binary
        }
        M::Fscale => binary,
        M::Fpatan | M::Fyl2x | M::Fyl2xp1 => {
            (first, second) = (1, 0);
            binary
        }
        M::Fabs | M::Fchs | M::Fsqrt | M::Frndint | M::F2xm1 => unary,
        M::Fprem | M::Fprem1 => remainder,
        M::Fxtract => extract,
        M::Fcom
        | M::Fcomp
        | M::Fcompp
        | M::Ficom
        | M::Ficomp
        | M::Fucom
        | M::Fucomp
        | M::Fucompp => {
            if !memory {
                second = st(1).unwrap_or(1);
            }
            compare::<D, false>
        }
        M::Fcomi | M::Fcomip | M::Fucomi | M::Fucomip => {
            second = st(1)?;
            compare::<D, true>
        }
        M::Ftst => {
            format = fpu::ZERO;
            compare::<D, false>
        }
        M::Fxam => examine,
        M::Fsin | M::Fcos | M::Fsincos | M::Fptan => trig,
        M::Fld | M::Fild | M::Fbld => {
            if !memory {
                second = st(0)?;
            }
            load
        }
        M::Fld1 | M::Fldz | M::Fldpi | M::Fldl2t | M::Fldl2e | M::Fldlg2 | M::Fldln2 => constant,
        M::Fst | M::Fstp | M::Fstpnce | M::Fist | M::Fistp | M::Fisttp | M::Fbstp => {
            if !memory {
                first = st(0)?;
            }
            store
        }
        M::Fxch => {
            second = st(1)?;
            exchange
        }
        M::Fcmovb
        | M::Fcmove
        | M::Fcmovbe
        | M::Fcmovu
        | M::Fcmovnb
        | M::Fcmovne
        | M::Fcmovnbe
        | M::Fcmovnu => {
            second = st(1)?;
            match mnemonic {
                M::Fcmovb => conditional::<D, { flags::CARRY }, false>,
                M::Fcmove => conditional::<D, { flags::ZERO }, false>,
                M::Fcmovbe => conditional::<D, { flags::CARRY | flags::ZERO }, false>,
                M::Fcmovu => conditional::<D, { flags::PARITY }, false>,
                M::Fcmovnb => conditional::<D, { flags::CARRY }, true>,
                M::Fcmovne => conditional::<D, { flags::ZERO }, true>,
                M::Fcmovnbe => conditional::<D, { flags::CARRY | flags::ZERO }, true>,
                _ => conditional::<D, { flags::PARITY }, true>,
            }
        }
        M::Ffree | M::Ffreep => {
            first = st(0)?;
            free
        }
        M::Fincstp | M::Fdecstp => step,
        M::Fnop => fpu::begin,
        M::Wait | M::Fdisi | M::Feni | M::Fsetpm => wait,
        M::Fndisi | M::Fneni | M::Fnsetpm => nothing,
        M::Finit | M::Fninit => bools!(init[] mnemonic == M::Finit),
        M::Fclex | M::Fnclex => bools!(clear[] mnemonic == M::Fclex),
        M::Fldcw => load_control,
        M::Fstcw | M::Fnstcw => bools!(store_control[] mnemonic == M::Fstcw),
        M::Fstsw | M::Fnstsw => bools!(store_status[] mnemonic == M::Fstsw, memory),
        M::Fstenv | M::Fnstenv | M::Fsave | M::Fnsave => bools!(store_environment[]
            matches!(mnemonic, M::Fstenv | M::Fsave),
            wide,
            matches!(mnemonic, M::Fsave | M::Fnsave)
        ),
        M::Fldenv | M::Frstor => bools!(load_environment[] wide, mnemonic == M::Frstor),
        _ => return None,
    };
    op.first = first;
    op.second = second;
    op.third = format;
    op.extra = match mnemonic {
        M::Fcompp | M::Fucompp => 2,
        M::Faddp
        | M::Fsubp
        | M::Fsubrp
        | M::Fmulp
        | M::Fdivp
        | M::Fdivrp
        | M::Fcomp
        | M::Ficomp
        | M::Fucomp
        | M::Fcomip
        | M::Fucomip
        | M::Fstp
        | M::Fstpnce
        | M::Fistp
        | M::Fisttp
        | M::Fbstp
        | M::Ffreep
        | M::Fpatan
        | M::Fyl2x
        | M::Fyl2xp1 => 1,
        _ => 0,
    };
    Some(run)
}

fn place(instruction: &Instruction, index: u32) -> Option<(u8, u8)> {
    if index >= instruction.op_count() {
        return None;
    }
    match instruction.op_kind(index) {
        OpKind::Register => {
            let register = instruction.op_register(index);
            let general = |kind| slot(register).map(|slot| (kind, slot));
            mm_slot(register)
                .map(|slot| (mmx::MM, slot))
                .or_else(|| xmm_slot(register).map(|slot| (mmx::XMM, slot)))
                .or_else(|| register.is_gpr64().then(|| general(mmx::R64)).flatten())
                .or_else(|| register.is_gpr32().then(|| general(mmx::R32)).flatten())
        }
        OpKind::Memory => {
            let kind = match instruction.memory_size().size() {
                2 => mmx::M16,
                4 => mmx::M32,
                8 => mmx::M64,
                16 => mmx::M128,
                _ => return None,
            };
            Some((kind, 0))
        }
        OpKind::Immediate8 => Some((mmx::IMM, 0)),
        _ => None,
    }
}

fn media<D>(instruction: &Instruction, bits: u32, op: &mut Op<D>) -> Option<Handler<D>> {
    let mnemonic = instruction.mnemonic();
    let exclusive = matches!(
        mnemonic,
        M::Emms
            | M::Maskmovq
            | M::Movntq
            | M::Movdq2q
            | M::Movq2dq
            | M::Pshufw
            | M::Cvtpi2ps
            | M::Cvtps2pi
            | M::Cvttps2pi
            | M::Cvtpi2pd
            | M::Cvtpd2pi
            | M::Cvttpd2pi
    );
    let uses_mm = (0..instruction.op_count()).any(|index| {
        instruction.op_kind(index) == OpKind::Register && instruction.op_register(index).is_mm()
    });
    if !exclusive && !uses_mm {
        return None;
    }
    if mnemonic == M::Emms {
        return Some(mmx::emms);
    }
    if mnemonic == M::Maskmovq {
        let mask = match instruction.op_kind(0) {
            OpKind::MemorySegRDI => u64::MAX,
            OpKind::MemorySegEDI => 0xFFFF_FFFF,
            _ => return None,
        };
        let segment = effective_segment(segment_index(instruction.memory_segment())?, bits);
        let (value, select) = (place(instruction, 1)?, place(instruction, 2)?);
        op.memory = Mem {
            displacement: 0,
            mask,
            base: RDI,
            index: ZERO_REGISTER,
            scale: 0,
            segment,
        };
        (op.first, op.second) = (value.1, select.1);
        return Some(mmx::masked_store);
    }
    let (target, target_slot) = place(instruction, 0)?;
    let (source, source_slot) = place(instruction, 1)?;
    let run: Handler<D> = match mnemonic {
        M::Movd | M::Movq | M::Movntq | M::Movdq2q | M::Movq2dq if target == mmx::MM => {
            pick!(source, load, [MM, M32, M64, R32, R64, XMM])
        }
        M::Movd | M::Movq | M::Movntq | M::Movdq2q | M::Movq2dq => {
            pick!(target, store, [M32, M64, R32, R64, XMM])
        }
        M::Pinsrw => pick!(source, insert, [R32, R64, M16]),
        M::Pextrw => mmx::extract,
        M::Pmovmskb => mmx::move_mask,
        M::Cvtpi2ps | M::Cvtpi2pd => bools!(mmx::to_float[] source != mmx::MM),
        M::Cvtps2pi | M::Cvttps2pi | M::Cvtpd2pi | M::Cvttpd2pi => {
            bools!(mmx::to_integer[] source != mmx::XMM)
        }
        M::Paddb
        | M::Paddw
        | M::Paddd
        | M::Paddq
        | M::Psubb
        | M::Psubw
        | M::Psubd
        | M::Psubq
        | M::Paddsb
        | M::Paddsw
        | M::Psubsb
        | M::Psubsw
        | M::Paddusb
        | M::Paddusw
        | M::Psubusb
        | M::Psubusw
        | M::Pmullw
        | M::Pmulhw
        | M::Pmulhuw
        | M::Pmulhrsw
        | M::Pmuludq
        | M::Pmaddwd
        | M::Pmaddubsw
        | M::Pcmpeqb
        | M::Pcmpeqw
        | M::Pcmpeqd
        | M::Pcmpgtb
        | M::Pcmpgtw
        | M::Pcmpgtd
        | M::Pand
        | M::Pandn
        | M::Por
        | M::Pxor
        | M::Psllw
        | M::Pslld
        | M::Psllq
        | M::Psrlw
        | M::Psrld
        | M::Psrlq
        | M::Psraw
        | M::Psrad
        | M::Pavgb
        | M::Pavgw
        | M::Pmaxsw
        | M::Pminsw
        | M::Pmaxub
        | M::Pminub
        | M::Psadbw
        | M::Pabsb
        | M::Pabsw
        | M::Pabsd
        | M::Psignb
        | M::Psignw
        | M::Psignd
        | M::Pshufb
        | M::Phaddw
        | M::Phaddd
        | M::Phaddsw
        | M::Phsubw
        | M::Phsubd
        | M::Phsubsw
        | M::Packsswb
        | M::Packssdw
        | M::Packuswb
        | M::Punpcklbw
        | M::Punpcklwd
        | M::Punpckldq
        | M::Punpckhbw
        | M::Punpckhwd
        | M::Punpckhdq
        | M::Palignr
        | M::Pshufw
            if target == mmx::MM =>
        {
            pick!(source, binary, [MM, M32, M64, IMM])
        }
        _ => return None,
    };
    (op.first, op.second) = (target_slot, source_slot);
    Some(run)
}

fn extended<D>(instruction: &Instruction) -> Option<Handler<D>> {
    let mnemonic = instruction.mnemonic();
    let wide = matches!(
        mnemonic,
        M::Fxsave64 | M::Fxrstor64 | M::Xsave64 | M::Xsaveopt64 | M::Xsavec64 | M::Xrstor64
    );
    let run: Handler<D> = match mnemonic {
        M::Ldmxcsr | M::Vldmxcsr => bools!(state::load_mxcsr[] mnemonic == M::Vldmxcsr),
        M::Stmxcsr | M::Vstmxcsr => bools!(state::store_mxcsr[] mnemonic == M::Vstmxcsr),
        M::Fxsave | M::Fxsave64 => bools!(state::fxsave[] wide),
        M::Fxrstor | M::Fxrstor64 => bools!(state::fxrstor[] wide),
        M::Xsave | M::Xsave64 | M::Xsaveopt | M::Xsaveopt64 | M::Xsavec | M::Xsavec64 => {
            bools!(state::xsave[]
                wide,
                matches!(mnemonic, M::Xsavec | M::Xsavec64),
                matches!(mnemonic, M::Xsaveopt | M::Xsaveopt64)
            )
        }
        M::Xrstor | M::Xrstor64 => bools!(state::xrstor[] wide),
        M::Xgetbv => state::get_extended,
        M::Xsetbv => state::set_extended,
        M::Clflush | M::Clflushopt | M::Clwb => state::flush,
        M::Movnti => match instruction.op_register(1).size() {
            4 => state::store_nontemporal::<D, W32>,
            8 => state::store_nontemporal::<D, W64>,
            _ => return None,
        },
        _ => return None,
    };
    Some(run)
}
