use super::{elements, get, set, sx};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::Outcome;
use crate::interpret::simd::{
    clip, evex_fetch, evex_put, require_avx512, to_bytes, zmm, INVALID_OPCODE,
};

fn address<D, const INDEX: u32>(engine: &Engine<D>, op: &Op<D>, i: u32) -> u64 {
    let (cpu, memory) = (&engine.cpu, &op.memory);
    let index = sx(get(&zmm(cpu, memory.index), INDEX, i), INDEX) as u64;
    let effective = memory
        .displacement
        .wrapping_add(cpu.regs[(memory.base & 31) as usize])
        .wrapping_add(index << memory.scale)
        & memory.mask;
    effective.wrapping_add(cpu.bases[(memory.segment & 7) as usize]) & cpu.linear_mask
}

pub(crate) fn gather<D, const ELEMENT: u32, const INDEX: u32>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let selector = (op.evex & 7) as usize;
    if selector == 0 || op.first == op.memory.index {
        return Err(engine.interrupt(INVALID_OPCODE));
    }
    let count = elements(op, ELEMENT.max(INDEX));
    let length = count * ELEMENT.max(INDEX);
    let target = (op.first & 31) as usize;
    let mut wrote = false;
    for i in 0..count {
        if engine.cpu.k[selector] >> i & 1 == 0 {
            continue;
        }
        let mut buffer = [0; 8];
        let at = address::<D, INDEX>(engine, op, i);
        evex_fetch(engine, at, &mut buffer[..ELEMENT as usize / 8])?;
        if !wrote {
            engine.cpu.zmm[target] = clip(engine.cpu.zmm[target], length);
            wrote = true;
        }
        set(
            &mut engine.cpu.zmm[target],
            ELEMENT,
            i,
            u64::from_le_bytes(buffer),
        );
        engine.cpu.k[selector] &= !(1 << i);
    }
    engine.cpu.k[selector] = 0;
    engine.cpu.zmm[target] = clip(engine.cpu.zmm[target], count * ELEMENT);
    Ok(())
}

pub(crate) fn scatter<D, const ELEMENT: u32, const INDEX: u32>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let selector = (op.evex & 7) as usize;
    if selector == 0 {
        return Err(engine.interrupt(INVALID_OPCODE));
    }
    let count = elements(op, ELEMENT.max(INDEX));
    let source = to_bytes(zmm(&engine.cpu, op.third));
    let size = ELEMENT as usize / 8;
    for i in 0..count {
        if engine.cpu.k[selector] >> i & 1 == 0 {
            continue;
        }
        let at = address::<D, INDEX>(engine, op, i);
        evex_put(engine, at, &source[i as usize * size..][..size])?;
        engine.cpu.k[selector] &= !(1 << i);
    }
    engine.cpu.k[selector] = 0;
    Ok(())
}
