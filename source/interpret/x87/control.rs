use super::pending;
use crate::arch::cpu::RAX;
use crate::arch::f80::F80;
use crate::arch::x87::{TAG_EMPTY, X87};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width, W16};
use crate::interpret::simd::{read_m16, write_m16};

const ALL_MASKED: u16 = 0x3F;
const RESERVED_HIGH: u32 = 0xFFFF_0000;

fn wait<D, const WAIT: bool>(engine: &mut Engine<D>) -> Outcome {
    if WAIT {
        pending(engine)?;
    }
    Ok(())
}

pub(crate) fn init<D, const WAIT: bool>(engine: &mut Engine<D>, _: &Op<D>) -> Outcome {
    wait::<D, WAIT>(engine)?;
    engine.cpu.x87.reset();
    Ok(())
}

pub(crate) fn clear<D, const WAIT: bool>(engine: &mut Engine<D>, _: &Op<D>) -> Outcome {
    wait::<D, WAIT>(engine)?;
    engine.cpu.x87.clear_exceptions();
    Ok(())
}

pub(crate) fn load_control<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    pending(engine)?;
    let control = read_m16(engine, op)?;
    let x87 = &mut engine.cpu.x87;
    x87.control = control;
    x87.summarize();
    Ok(())
}

pub(crate) fn store_control<D, const WAIT: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    wait::<D, WAIT>(engine)?;
    let control = engine.cpu.x87.control;
    write_m16(engine, op, control)
}

pub(crate) fn store_status<D, const WAIT: bool, const MEMORY: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    wait::<D, WAIT>(engine)?;
    let status = engine.cpu.x87.status;
    if MEMORY {
        return write_m16(engine, op, status);
    }
    W16::set_register(&mut engine.cpu, RAX, status.into());
    Ok(())
}

fn tag_word(x87: &X87) -> u16 {
    (0..8).fold(0, |tag, phys| {
        let value = if x87.tag_of(phys) == TAG_EMPTY {
            TAG_EMPTY
        } else {
            X87::classify_tag(x87.regs[phys])
        };
        tag | value << (2 * phys)
    })
}

fn size(wide: bool, full: bool) -> usize {
    (if wide { 28 } else { 14 }) + if full { 80 } else { 0 }
}

pub(crate) fn store_environment<D, const WAIT: bool, const WIDE: bool, const FULL: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    wait::<D, WAIT>(engine)?;
    let x87 = &engine.cpu.x87;
    let fields = [
        u32::from(x87.control) | RESERVED_HIGH,
        u32::from(x87.status) | RESERVED_HIGH,
        u32::from(tag_word(x87)) | RESERVED_HIGH,
        x87.ip as u32,
        u32::from(x87.cs) | u32::from(x87.opcode) << 16,
        x87.dp as u32,
        u32::from(x87.ds) | RESERVED_HIGH,
    ];
    let mut area = [0u8; 108];
    let mut at = 0;
    for field in fields {
        let bytes = field.to_le_bytes();
        let width = if WIDE { 4 } else { 2 };
        area[at..at + width].copy_from_slice(&bytes[..width]);
        at += width;
    }
    if FULL {
        for index in 0..8 {
            area[at + 10 * index..at + 10 * index + 10].copy_from_slice(&x87.st(index).to_bytes());
        }
    }
    let address = engine.linear(op);
    engine.guest_write(address, &area[..size(WIDE, FULL)], 0)?;
    let x87 = &mut engine.cpu.x87;
    if FULL {
        x87.reset();
    } else {
        x87.control |= ALL_MASKED;
        x87.summarize();
    }
    Ok(())
}

pub(crate) fn load_environment<D, const WIDE: bool, const FULL: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    pending(engine)?;
    let mut area = [0u8; 108];
    let address = engine.linear(op);
    engine.guest_read(address, &mut area[..size(WIDE, FULL)])?;
    let field = |index: usize| {
        if WIDE {
            u32::from_le_bytes(area[4 * index..4 * index + 4].try_into().unwrap())
        } else {
            u32::from(u16::from_le_bytes([area[2 * index], area[2 * index + 1]]))
        }
    };
    let x87 = &mut engine.cpu.x87;
    x87.control = field(0) as u16;
    x87.status = field(1) as u16;
    x87.ip = field(3).into();
    x87.cs = field(4) as u16;
    x87.opcode = (field(4) >> 16) as u16 & 0x7FF;
    x87.dp = field(5).into();
    x87.ds = field(6) as u16;
    if FULL {
        let at = size(WIDE, false);
        for index in 0..8 {
            let phys = x87.phys(index);
            let bytes = area[at + 10 * index..at + 10 * index + 10]
                .try_into()
                .unwrap();
            x87.regs[phys] = F80::from_bytes(bytes);
        }
    }
    let tag = field(2);
    let ftw = (0..8)
        .filter(|&phys| (tag >> (2 * phys)) & 3 != u32::from(TAG_EMPTY))
        .fold(0, |ftw, phys| ftw | 1 << phys);
    x87.set_abridged_tag(ftw);
    x87.summarize();
    Ok(())
}
