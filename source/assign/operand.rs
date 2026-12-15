use iced_x86::{Instruction, OpKind, Register as Iced, RoundingControl};

use crate::arch::cpu::{HIGH_BYTE, ZERO_BASE, ZERO_REGISTER};
use crate::arch::register::SEGMENT_FS;
use crate::engine::block::Mem;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Register,
    Memory,
    Immediate,
    Other,
}

macro_rules! by_width {
    ($bits:expr, $name:ident $(, $rest:tt)*) => {
        match $bits {
            8 => $name::<D, W8 $(, $rest)*> as Handler<D>,
            16 => $name::<D, W16 $(, $rest)*>,
            32 => $name::<D, W32 $(, $rest)*>,
            64 => $name::<D, W64 $(, $rest)*>,
            _ => return None,
        }
    };
}

macro_rules! by_place {
    ($kind:expr, $bits:expr, $name:ident $(, $rest:tt)*) => {
        match $kind {
            Kind::Register => by_width!($bits, $name, InRegister $(, $rest)*),
            Kind::Memory => by_width!($bits, $name, InMemory $(, $rest)*),
            _ => return None,
        }
    };
}

macro_rules! by_source {
    ($kind:expr, $bits:expr, $name:ident $(, $rest:tt)*) => {
        match $kind {
            Kind::Register => by_width!($bits, $name, FromRegister $(, $rest)*),
            Kind::Memory => by_width!($bits, $name, FromMemory $(, $rest)*),
            Kind::Immediate => by_width!($bits, $name, FromImmediate $(, $rest)*),
            Kind::Other => return None,
        }
    };
}

pub(super) use {by_place, by_source, by_width};

pub(super) fn slot(register: Iced) -> Option<u8> {
    let offset = |first: Iced| (register as u32 - first as u32) as u8;
    if register.is_gpr64() {
        Some(offset(Iced::RAX))
    } else if register.is_gpr32() {
        Some(offset(Iced::EAX))
    } else if register.is_gpr16() {
        Some(offset(Iced::AX))
    } else if register.is_gpr8() {
        Some(match offset(Iced::AL) {
            low @ 0..=3 => low,
            high @ 4..=7 => HIGH_BYTE + high - 4,
            other => other - 4,
        })
    } else {
        None
    }
}

pub(super) fn xmm_slot(register: Iced) -> Option<u8> {
    register
        .is_xmm()
        .then(|| (register as u32 - Iced::XMM0 as u32) as u8)
        .filter(|index| *index < 16)
}

pub(super) fn ymm_slot(register: Iced) -> Option<u8> {
    register
        .is_ymm()
        .then(|| (register as u32 - Iced::YMM0 as u32) as u8)
        .filter(|index| *index < 16)
}

pub(super) fn vector_slot(register: Iced) -> Option<(u8, bool)> {
    xmm_slot(register)
        .map(|slot| (slot, false))
        .or_else(|| ymm_slot(register).map(|slot| (slot, true)))
}

pub(super) fn mm_slot(register: Iced) -> Option<u8> {
    register
        .is_mm()
        .then(|| (register as u32 - Iced::MM0 as u32) as u8)
}

pub(super) fn st_slot(register: Iced) -> Option<u8> {
    register
        .is_st()
        .then(|| (register as u32 - Iced::ST0 as u32) as u8)
}

pub(super) fn k_slot(register: Iced) -> Option<u8> {
    register
        .is_k()
        .then(|| (register as u32 - Iced::K0 as u32) as u8)
        .filter(|index| *index < 8)
}

pub(super) fn evex_vector_slot(register: Iced) -> Option<(u8, u8)> {
    if register.is_xmm() {
        Some(((register as u32 - Iced::XMM0 as u32) as u8, 0))
    } else if register.is_ymm() {
        Some(((register as u32 - Iced::YMM0 as u32) as u8, 1))
    } else if register.is_zmm() {
        Some(((register as u32 - Iced::ZMM0 as u32) as u8, 2))
    } else {
        None
    }
    .filter(|(index, _)| *index < 32)
}

pub(super) fn pack_evex(instruction: &Instruction) -> u8 {
    let mask = k_slot(instruction.op_mask()).unwrap_or(0);
    let zeroing = u8::from(instruction.zeroing_masking()) << 3;
    let broadcast = u8::from(instruction.is_broadcast()) << 4;
    let rounding = match instruction.rounding_control() {
        RoundingControl::RoundToNearest => 1,
        RoundingControl::RoundDown => 2,
        RoundingControl::RoundUp => 3,
        RoundingControl::RoundTowardZero => 4,
        RoundingControl::None if instruction.suppress_all_exceptions() => 5,
        RoundingControl::None => 0,
    } << 5;
    mask | zeroing | broadcast | rounding
}

pub(super) fn segment_index(register: Iced) -> Option<u8> {
    register
        .is_segment_register()
        .then(|| (register as u32 - Iced::ES as u32) as u8)
}

pub(super) fn kind(instruction: &Instruction, index: u32) -> Kind {
    if index >= instruction.op_count() {
        return Kind::Other;
    }
    match instruction.op_kind(index) {
        OpKind::Register if slot(instruction.op_register(index)).is_some() => Kind::Register,
        OpKind::Memory => Kind::Memory,
        OpKind::Immediate8
        | OpKind::Immediate8_2nd
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate64
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64 => Kind::Immediate,
        _ => Kind::Other,
    }
}

pub(super) fn width(instruction: &Instruction, index: u32) -> u32 {
    if index >= instruction.op_count() {
        return 0;
    }
    match instruction.op_kind(index) {
        OpKind::Register => instruction.op_register(index).size() as u32 * 8,
        OpKind::Memory => instruction.memory_size().size() as u32 * 8,
        OpKind::Immediate8to16 | OpKind::Immediate16 => 16,
        OpKind::Immediate8to32 | OpKind::Immediate32 => 32,
        OpKind::Immediate8to64 | OpKind::Immediate32to64 | OpKind::Immediate64 => 64,
        _ => 0,
    }
}

pub(super) fn memory(instruction: &Instruction, bits: u32) -> Option<Mem> {
    let base = instruction.memory_base();
    let index = instruction.memory_index();
    if base.is_gpr16() || index.is_gpr16() || instruction.memory_displ_size() == 2 {
        return None;
    }
    let relative = base == Iced::RIP || base == Iced::EIP;
    let narrow = bits == 32 || base == Iced::EIP || base.is_gpr32() || index.is_gpr32();
    let register = |register: Iced| {
        if register == Iced::None {
            Some(ZERO_REGISTER)
        } else {
            slot(register)
        }
    };
    let index_slot = if index == Iced::None {
        ZERO_REGISTER
    } else if instruction.is_vsib() {
        evex_vector_slot(index).map(|(slot, _)| slot)?
    } else {
        slot(index)?
    };
    let segment = segment_index(instruction.memory_segment())?;
    Some(Mem {
        displacement: instruction.memory_displacement64(),
        mask: if narrow { 0xFFFF_FFFF } else { u64::MAX },
        base: if relative {
            ZERO_REGISTER
        } else {
            register(base)?
        },
        index: index_slot,
        scale: instruction.memory_index_scale().trailing_zeros() as u8,
        segment: effective_segment(segment, bits),
    })
}

pub(super) fn effective_segment(segment: u8, bits: u32) -> u8 {
    if bits == 64 && usize::from(segment) < SEGMENT_FS {
        ZERO_BASE
    } else {
        segment
    }
}

pub(super) fn condition(instruction: &Instruction) -> u8 {
    (instruction.condition_code() as u8).wrapping_sub(1) & 15
}
