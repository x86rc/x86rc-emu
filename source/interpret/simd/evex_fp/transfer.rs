use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::Outcome;
use crate::interpret::simd::evex_fp::{raw, set, Zmm};
use crate::interpret::simd::{
    clip, evex_fetch, evex_full, evex_load_masked, evex_mask_bits, evex_put, evex_store_masked,
    evex_zeroing, require_avx512, set_zmm, to_bytes, xmm, zmm, GENERAL_PROTECTION, INVALID_OPCODE,
};

pub(crate) fn store_vector<D, const SIZE: usize, const ALIGNED: bool, const SUPPRESS: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = usize::from(op.extra);
    let active = evex_mask_bits(&engine.cpu, op.evex) & evex_full(count);
    let address = engine.linear(op);
    if ALIGNED && active != 0 && address & (count * SIZE - 1) as u64 != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    if !SUPPRESS {
        engine.check_access(address, count * SIZE, true)?;
    }
    let start = op.immediate as usize * SIZE;
    let bytes = to_bytes(zmm(&engine.cpu, op.third));
    evex_store_masked(
        engine,
        address,
        &bytes[start..][..count * SIZE],
        SIZE,
        active,
    )
}

pub(crate) fn half<D, const HIGH: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let lane = if MEM {
        let address = engine.linear(op);
        u64::from_le_bytes(engine.read(address)?)
    } else {
        (xmm(&engine.cpu, op.third) >> if HIGH { 0 } else { 64 }) as u64
    };
    let base = xmm(&engine.cpu, op.second);
    let value = if HIGH {
        u128::from(base as u64) | u128::from(lane) << 64
    } else {
        base >> 64 << 64 | u128::from(lane)
    };
    set_zmm(&mut engine.cpu, op.first, [value, 0, 0, 0]);
    Ok(())
}

pub(crate) fn insert_ps<D, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let imm8 = op.immediate as u8;
    let lane = if MEM {
        let address = engine.linear(op);
        u32::from_le_bytes(engine.read(address)?)
    } else {
        (xmm(&engine.cpu, op.third) >> (32 * u32::from(imm8 >> 6))) as u32
    };
    let mut value = zmm(&engine.cpu, op.second);
    set(&mut value, usize::from(imm8 >> 4 & 3), 4, lane.into());
    for index in (0..4).filter(|index| imm8 >> index & 1 != 0) {
        set(&mut value, index, 4, 0);
    }
    set_zmm(&mut engine.cpu, op.first, [value[0], 0, 0, 0]);
    Ok(())
}

pub(crate) fn extract_gpr<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let lane = xmm(&engine.cpu, op.third) >> (32 * (op.immediate & 3));
    engine.cpu.regs[(op.first & 31) as usize] = u64::from(lane as u32);
    Ok(())
}

pub(crate) fn compress<D, const SIZE: usize, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = usize::from(op.extra);
    let active = evex_mask_bits(&engine.cpu, op.evex) & evex_full(count);
    let source = zmm(&engine.cpu, op.third);
    let mut value = [0; 4];
    for (packed, index) in (0..count)
        .filter(|index| active >> index & 1 != 0)
        .enumerate()
    {
        set(&mut value, packed, SIZE, raw(&source, index, SIZE));
    }
    let packed = active.count_ones() as usize;
    if MEM {
        let address = engine.linear(op);
        let bytes = to_bytes(value);
        return evex_store_masked(
            engine,
            address,
            &bytes[..packed * SIZE],
            SIZE,
            evex_full(packed),
        );
    }
    if !evex_zeroing(op.evex) {
        let old = zmm(&engine.cpu, op.first);
        for index in packed..count {
            set(&mut value, index, SIZE, raw(&old, index, SIZE));
        }
    }
    set_zmm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn expand<D, const SIZE: usize, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = usize::from(op.extra);
    let active = evex_mask_bits(&engine.cpu, op.evex) & evex_full(count);
    let packed = active.count_ones() as usize;
    let source = if MEM {
        let address = engine.linear(op);
        evex_load_masked(engine, address, SIZE, packed, evex_full(packed))?
    } else {
        zmm(&engine.cpu, op.third)
    };
    let (old, zeroing) = (zmm(&engine.cpu, op.first), evex_zeroing(op.evex));
    let (mut value, mut next) = ([0; 4], 0);
    for index in 0..count {
        let lane = if active >> index & 1 != 0 {
            next += 1;
            raw(&source, next - 1, SIZE)
        } else if zeroing {
            continue;
        } else {
            raw(&old, index, SIZE)
        };
        set(&mut value, index, SIZE, lane);
    }
    set_zmm(&mut engine.cpu, op.first, value);
    Ok(())
}

fn element<D, const QUAD: bool>(engine: &Engine<D>, op: &Op<D>, index: &Zmm, lane: usize) -> u64 {
    let memory = &op.memory;
    let offset = if QUAD {
        raw(index, lane, 8)
    } else {
        raw(index, lane, 4) as u32 as i32 as u64
    };
    let effective = memory
        .displacement
        .wrapping_add(engine.cpu.regs[(memory.base & 31) as usize])
        .wrapping_add(offset << memory.scale)
        & memory.mask;
    effective.wrapping_add(engine.cpu.bases[(memory.segment & 7) as usize]) & engine.cpu.linear_mask
}

pub(crate) fn gather<D, const SIZE: usize, const QUAD: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let (mask, slot) = ((op.evex & 7) as usize, (op.first & 31) as usize);
    if mask == 0 || slot == (op.memory.index & 31) as usize {
        return Err(engine.interrupt(INVALID_OPCODE));
    }
    let count = usize::from(op.extra);
    let length = (count * SIZE.max(if QUAD { 8 } else { 4 }) * 8) as u32;
    let index = zmm(&engine.cpu, op.memory.index);
    let mut wrote = false;
    for lane in 0..count {
        if engine.cpu.k[mask] >> lane & 1 == 0 {
            continue;
        }
        let address = element::<D, QUAD>(engine, op, &index, lane);
        let mut buffer = [0; 8];
        evex_fetch(engine, address, &mut buffer[..SIZE])?;
        if !wrote {
            engine.cpu.zmm[slot] = clip(engine.cpu.zmm[slot], length);
            wrote = true;
        }
        set(
            &mut engine.cpu.zmm[slot],
            lane,
            SIZE,
            u64::from_le_bytes(buffer),
        );
        engine.cpu.k[mask] &= !(1 << lane);
    }
    engine.cpu.k[mask] = 0;
    engine.cpu.zmm[slot] = clip(engine.cpu.zmm[slot], (count * SIZE * 8) as u32);
    Ok(())
}

pub(crate) fn scatter<D, const SIZE: usize, const QUAD: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let mask = (op.evex & 7) as usize;
    if mask == 0 {
        return Err(engine.interrupt(INVALID_OPCODE));
    }
    let count = usize::from(op.extra);
    let (index, source) = (
        zmm(&engine.cpu, op.memory.index),
        to_bytes(zmm(&engine.cpu, op.third)),
    );
    for lane in 0..count {
        if engine.cpu.k[mask] >> lane & 1 == 0 {
            continue;
        }
        let address = element::<D, QUAD>(engine, op, &index, lane);
        evex_put(engine, address, &source[lane * SIZE..][..SIZE])?;
        engine.cpu.k[mask] &= !(1 << lane);
    }
    engine.cpu.k[mask] = 0;
    Ok(())
}
