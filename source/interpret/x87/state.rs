use crate::arch::cpu::{Cpu, RAX, RCX, RDX};
use crate::arch::f80::F80;
use crate::arch::float::{MXCSR_DEFAULT, MXCSR_MASK};
use crate::arch::x87::{DEFAULT_CONTROL, DEFAULT_TAG, X87};
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width, W32};
use crate::interpret::simd::{
    read_m32, require_avx, write_m32, GENERAL_PROTECTION, INVALID_OPCODE,
};

const X87_STATE: u64 = 1 << 0;
const SSE_STATE: u64 = 1 << 1;
const AVX_STATE: u64 = 1 << 2;
const OPMASK_STATE: u64 = 1 << 5;
const ZMM_HI256_STATE: u64 = 1 << 6;
const HI16_ZMM_STATE: u64 = 1 << 7;
const AVX512_STATE: u64 = OPMASK_STATE | ZMM_HI256_STATE | HI16_ZMM_STATE;
const ALL_XCR0: u64 = X87_STATE | SSE_STATE | AVX_STATE | AVX512_STATE;
const COMPACTED: u64 = 1 << 63;
const OSXSAVE: u64 = 1 << 18;
const LEGACY: usize = 512;
const HEADER: usize = 576;
const AREA: usize = 2688;

const EXTENDED: [(u64, usize, usize); 4] = [
    (AVX_STATE, 576, 256),
    (OPMASK_STATE, 1088, 64),
    (ZMM_HI256_STATE, 1152, 512),
    (HI16_ZMM_STATE, 1664, 1024),
];

fn word(area: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([area[at], area[at + 1]])
}

fn dword(area: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(area[at..at + 4].try_into().unwrap())
}

fn qword(area: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(area[at..at + 8].try_into().unwrap())
}

fn lane(area: &[u8], at: usize) -> u128 {
    u128::from_le_bytes(area[at..at + 16].try_into().unwrap())
}

fn put(area: &mut [u8], at: usize, bytes: &[u8]) {
    area[at..at + bytes.len()].copy_from_slice(bytes);
}

fn registers(cpu: &Cpu) -> usize {
    if cpu.bits == 64 {
        16
    } else {
        8
    }
}

fn offsets(compact: bool, layout: u64) -> [(u64, usize, usize); 4] {
    let mut cursor = HEADER;
    EXTENDED.map(|(bit, standard, size)| {
        if compact {
            let at = cursor;
            if layout & bit != 0 {
                cursor += size;
            }
            (bit, at, size)
        } else {
            (bit, standard, size)
        }
    })
}

fn save_legacy(cpu: &Cpu, area: &mut [u8], components: u64, wide: bool) {
    let regs = registers(cpu);
    if components & X87_STATE != 0 {
        let x87 = &cpu.x87;
        put(area, 0, &x87.control.to_le_bytes());
        put(area, 2, &x87.status.to_le_bytes());
        put(area, 4, &[x87.abridged_tag(), 0]);
        put(area, 6, &x87.opcode.to_le_bytes());
        if wide {
            put(area, 8, &x87.ip.to_le_bytes());
            put(area, 16, &x87.dp.to_le_bytes());
        } else {
            put(area, 8, &(x87.ip as u32).to_le_bytes());
            put(area, 12, &u32::from(x87.cs).to_le_bytes());
            put(area, 16, &(x87.dp as u32).to_le_bytes());
            put(area, 20, &u32::from(x87.ds).to_le_bytes());
        }
        for index in 0..8 {
            let value = x87.st(index);
            let slot = u128::from(value.significand) | u128::from(value.sign_exp) << 64;
            put(area, 32 + 16 * index, &slot.to_le_bytes());
        }
    }
    if components & (SSE_STATE | AVX_STATE) != 0 {
        put(area, 24, &cpu.mxcsr.to_le_bytes());
        put(area, 28, &MXCSR_MASK.to_le_bytes());
    }
    if components & SSE_STATE != 0 {
        for (index, zmm) in cpu.zmm.iter().take(regs).enumerate() {
            put(area, 160 + 16 * index, &zmm[0].to_le_bytes());
        }
    }
}

fn save_extended(cpu: &Cpu, area: &mut [u8], bit: u64, at: usize) -> usize {
    let regs = registers(cpu);
    match bit {
        AVX_STATE => {
            for (index, zmm) in cpu.zmm.iter().take(regs).enumerate() {
                put(area, at + 16 * index, &zmm[1].to_le_bytes());
            }
            16 * regs
        }
        OPMASK_STATE => {
            for (index, mask) in cpu.k.iter().enumerate() {
                put(area, at + 8 * index, &mask.to_le_bytes());
            }
            64
        }
        ZMM_HI256_STATE => {
            for (index, zmm) in cpu.zmm.iter().take(regs).enumerate() {
                put(area, at + 32 * index, &zmm[2].to_le_bytes());
                put(area, at + 32 * index + 16, &zmm[3].to_le_bytes());
            }
            32 * regs
        }
        HI16_ZMM_STATE if cpu.bits == 64 => {
            for (index, zmm) in cpu.zmm[16..].iter().enumerate() {
                for (part, value) in zmm.iter().enumerate() {
                    put(area, at + 64 * index + 16 * part, &value.to_le_bytes());
                }
            }
            1024
        }
        _ => 0,
    }
}

fn restore_x87(x87: &mut X87, area: &[u8], wide: bool) {
    x87.control = word(area, 0);
    x87.status = word(area, 2);
    x87.opcode = word(area, 6) & 0x7FF;
    if wide {
        x87.ip = qword(area, 8);
        x87.dp = qword(area, 16);
    } else {
        x87.ip = dword(area, 8).into();
        x87.cs = word(area, 12);
        x87.dp = dword(area, 16).into();
        x87.ds = word(area, 20);
    }
    for index in 0..8 {
        let phys = x87.phys(index);
        let at = 32 + 16 * index;
        x87.regs[phys] = F80::from_bytes(area[at..at + 10].try_into().unwrap());
    }
    x87.set_abridged_tag(area[4]);
    x87.summarize();
}

fn aligned<D>(engine: &mut Engine<D>, op: &Op<D>, alignment: u64) -> Result<u64, Trap> {
    let address = engine.linear(op);
    if address & (alignment - 1) != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    Ok(address)
}

fn extended<D>(engine: &mut Engine<D>) -> Outcome {
    if engine.cpu.control[4] & OSXSAVE == 0 {
        return Err(engine.interrupt(INVALID_OPCODE));
    }
    Ok(())
}

fn in_use(cpu: &Cpu, include_mxcsr: bool) -> u64 {
    let x87 = &cpu.x87;
    let x87_init = x87.control == DEFAULT_CONTROL
        && x87.status == 0
        && x87.tag == DEFAULT_TAG
        && x87.ip == 0
        && x87.dp == 0
        && x87.cs == 0
        && x87.ds == 0
        && x87.opcode == 0
        && x87.regs.iter().all(|&value| value == F80::ZERO);
    let sse_init = (!include_mxcsr || cpu.mxcsr == MXCSR_DEFAULT)
        && cpu.zmm[..16].iter().all(|zmm| zmm[0] == 0);
    let avx_init = cpu.zmm[..16].iter().all(|zmm| zmm[1] == 0);
    let opmask_init = cpu.k.iter().all(|&mask| mask == 0);
    let zmm_hi_init = cpu.zmm[..16].iter().all(|zmm| zmm[2] == 0 && zmm[3] == 0);
    let hi16_init = cpu.zmm[16..].iter().all(|&zmm| zmm == [0; 4]);
    [
        (x87_init, X87_STATE),
        (sse_init, SSE_STATE),
        (avx_init, AVX_STATE),
        (opmask_init, OPMASK_STATE),
        (zmm_hi_init, ZMM_HI256_STATE),
        (hi16_init, HI16_ZMM_STATE),
    ]
    .into_iter()
    .filter(|state| !state.0)
    .fold(0, |used, state| used | state.1)
}

pub(crate) fn load_mxcsr<D, const VEX: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = read_m32(engine, op)?;
    if value & !MXCSR_MASK != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    engine.cpu.mxcsr = value;
    Ok(())
}

pub(crate) fn store_mxcsr<D, const VEX: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = engine.cpu.mxcsr;
    write_m32(engine, op, value)
}

pub(crate) fn fxsave<D, const WIDE: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let address = aligned(engine, op, 16)?;
    let mut area = [0u8; LEGACY];
    save_legacy(&engine.cpu, &mut area, X87_STATE | SSE_STATE, WIDE);
    let size = 160 + 16 * registers(&engine.cpu);
    engine.guest_write(address, &area[..size], 0)
}

pub(crate) fn fxrstor<D, const WIDE: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let address = aligned(engine, op, 16)?;
    let mut area = [0u8; LEGACY];
    let regs = registers(&engine.cpu);
    engine.guest_read(address, &mut area[..160 + 16 * regs])?;
    let mxcsr = dword(&area, 24);
    if mxcsr & !MXCSR_MASK != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    let cpu = &mut engine.cpu;
    restore_x87(&mut cpu.x87, &area, WIDE);
    cpu.mxcsr = mxcsr;
    for (index, zmm) in cpu.zmm.iter_mut().take(regs).enumerate() {
        zmm[0] = lane(&area, 160 + 16 * index);
    }
    Ok(())
}

fn requested<D>(engine: &Engine<D>) -> u64 {
    let regs = &engine.cpu.regs;
    ((regs[usize::from(RDX)] << 32) | (regs[usize::from(RAX)] & 0xFFFF_FFFF)) & engine.cpu.xcr0
}

pub(crate) fn xsave<D, const WIDE: bool, const COMPACT: bool, const OPTIMIZED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    extended(engine)?;
    let address = aligned(engine, op, 64)?;
    let components = requested(engine);
    let used = in_use(&engine.cpu, COMPACT || engine.cpu.bits != 64) & components;
    let mask = engine.cpu.linear_mask;
    let present = if COMPACT {
        used
    } else {
        let header = address.wrapping_add(LEGACY as u64) & mask;
        u64::from_le_bytes(engine.read(header)?) & !components | used
    };
    let saved = if COMPACT || OPTIMIZED {
        used
    } else {
        components
    };
    let mut area = [0u8; AREA];
    save_legacy(&engine.cpu, &mut area, components, WIDE);
    put(&mut area, LEGACY, &present.to_le_bytes());
    if COMPACT {
        put(
            &mut area,
            LEGACY + 8,
            &(components | COMPACTED).to_le_bytes(),
        );
    }
    let x87 = saved & X87_STATE != 0;
    let sse = saved & SSE_STATE != 0;
    let mxcsr = if COMPACT {
        sse
    } else {
        components & (SSE_STATE | AVX_STATE) != 0
    };
    let lanes = 16 * registers(&engine.cpu);
    let mut regions = [(false, 0usize, 0usize); 9];
    regions[0] = (x87, 0, 24);
    regions[1] = (mxcsr, 24, 32);
    regions[2] = (x87, 32, 160);
    regions[3] = (sse, 160, 160 + lanes);
    regions[4] = (true, LEGACY, if COMPACT { HEADER } else { LEGACY + 8 });
    let table = offsets(COMPACT, components);
    for (slot, (bit, at, _)) in table.into_iter().enumerate() {
        if saved & bit != 0 {
            let written = save_extended(&engine.cpu, &mut area, bit, at);
            regions[5 + slot] = (written != 0, at, at + written);
        }
    }
    let extent = regions
        .iter()
        .filter(|region| region.0)
        .map(|region| region.2)
        .chain(
            table
                .into_iter()
                .filter(|&(bit, _, _)| components & bit != 0)
                .map(|(_, at, size)| at + size),
        )
        .max()
        .unwrap_or(0);
    engine.check_access(address, extent, true)?;
    for (_, start, end) in regions.into_iter().filter(|region| region.0) {
        let at = address.wrapping_add(start as u64) & mask;
        engine.guest_write(at, &area[start..end], 0)?;
    }
    Ok(())
}

pub(crate) fn xrstor<D, const WIDE: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    extended(engine)?;
    let address = aligned(engine, op, 64)?;
    let components = requested(engine);
    let mut area = [0u8; AREA];
    engine.guest_read(address, &mut area[..HEADER])?;
    let xcr0 = engine.cpu.xcr0;
    let present = qword(&area, LEGACY);
    let layout = qword(&area, LEGACY + 8);
    let compact = layout & COMPACTED != 0;
    let valid = if compact {
        layout & !COMPACTED & !xcr0 == 0
            && present & !layout == 0
            && area[LEGACY + 16..HEADER].iter().all(|&byte| byte == 0)
    } else {
        present & !xcr0 == 0 && layout == 0 && qword(&area, LEGACY + 16) == 0
    };
    let load = components & present;
    let mxcsr_loaded = if compact {
        load & SSE_STATE != 0
    } else {
        components & (SSE_STATE | AVX_STATE) != 0
    };
    let mxcsr = dword(&area, 24);
    if !valid || (mxcsr_loaded && mxcsr & !MXCSR_MASK != 0) {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    let table = offsets(compact, layout);
    for &(bit, at, size) in &table {
        if load & bit != 0 {
            let at_addr = address.wrapping_add(at as u64) & engine.cpu.linear_mask;
            engine.guest_read(at_addr, &mut area[at..at + size])?;
        }
    }
    let cpu = &mut engine.cpu;
    if load & X87_STATE != 0 {
        restore_x87(&mut cpu.x87, &area, WIDE);
    } else if components & X87_STATE != 0 {
        cpu.x87 = X87::new();
    }
    if mxcsr_loaded {
        cpu.mxcsr = mxcsr;
    } else if compact && components & SSE_STATE != 0 {
        cpu.mxcsr = MXCSR_DEFAULT;
    }
    let regs = registers(cpu);
    if components & SSE_STATE != 0 {
        for (index, zmm) in cpu.zmm.iter_mut().take(regs).enumerate() {
            zmm[0] = if load & SSE_STATE != 0 {
                lane(&area, 160 + 16 * index)
            } else {
                0
            };
        }
    }
    for (bit, at, _) in table {
        if components & bit == 0 {
            continue;
        }
        let active = load & bit != 0;
        match bit {
            AVX_STATE => {
                for (index, zmm) in cpu.zmm.iter_mut().take(regs).enumerate() {
                    zmm[1] = if active {
                        lane(&area, at + 16 * index)
                    } else {
                        0
                    };
                }
            }
            OPMASK_STATE => {
                for (index, mask) in cpu.k.iter_mut().enumerate() {
                    *mask = if active {
                        qword(&area, at + 8 * index)
                    } else {
                        0
                    };
                }
            }
            ZMM_HI256_STATE => {
                for (index, zmm) in cpu.zmm.iter_mut().take(regs).enumerate() {
                    zmm[2] = if active {
                        lane(&area, at + 32 * index)
                    } else {
                        0
                    };
                    zmm[3] = if active {
                        lane(&area, at + 32 * index + 16)
                    } else {
                        0
                    };
                }
            }
            HI16_ZMM_STATE if cpu.bits == 64 => {
                for (index, zmm) in cpu.zmm[16..].iter_mut().enumerate() {
                    for (part, value) in zmm.iter_mut().enumerate() {
                        *value = if active {
                            lane(&area, at + 64 * index + 16 * part)
                        } else {
                            0
                        };
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub(crate) fn get_extended<D>(engine: &mut Engine<D>, _: &Op<D>) -> Outcome {
    extended(engine)?;
    let cpu = &mut engine.cpu;
    if W32::register(cpu, RCX) != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    let xcr0 = cpu.xcr0;
    W32::set_register(cpu, RAX, xcr0);
    W32::set_register(cpu, RDX, xcr0 >> 32);
    Ok(())
}

pub(crate) fn set_extended<D>(engine: &mut Engine<D>, _: &Op<D>) -> Outcome {
    extended(engine)?;
    let cpu = &engine.cpu;
    let value = (W32::register(cpu, RDX) << 32) | W32::register(cpu, RAX);
    let valid = cpu.privilege == 0
        && W32::register(cpu, RCX) == 0
        && value & X87_STATE != 0
        && value & !ALL_XCR0 == 0
        && (value & AVX_STATE == 0 || value & SSE_STATE != 0)
        && (value & AVX512_STATE == 0
            || value & (SSE_STATE | AVX_STATE | AVX512_STATE)
                == SSE_STATE | AVX_STATE | AVX512_STATE);
    if !valid {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    engine.cpu.xcr0 = value;
    Ok(())
}

pub(crate) fn flush<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let address = engine.linear(op);
    engine.check_access(address, 1, false)
}

pub(crate) fn store_nontemporal<D, W: Width>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let value = W::register(&engine.cpu, op.second);
    let address = engine.linear(op);
    W::store(engine, address, value)
}
