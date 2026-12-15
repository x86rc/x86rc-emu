use super::{element, integer, scalar, set_element};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width, W64, W8};
use crate::interpret::simd::{
    read_m128, require_avx, set_xmm, set_ymm, src128, write_m128, write_m256, xmm, ymm,
    INVALID_OPCODE,
};

pub(crate) fn store<D, const VEX: bool, const WIDE: bool, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = ymm(&engine.cpu, op.third);
    if WIDE {
        write_m256::<D, ALIGNED>(engine, op, value)
    } else {
        write_m128::<D, ALIGNED>(engine, op, value[0])
    }
}

pub(crate) fn load_scalar<D, W: Width, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = integer::<D, W, MEM>(engine, op)?;
    set_xmm::<VEX>(&mut engine.cpu, op.first, value.into());
    Ok(())
}

pub(crate) fn extract<D, W: Width, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let index = u32::from(op.immediate as u8) % (128 / W::BITS);
    let value = (xmm(&engine.cpu, op.third) >> (index * W::BITS)) as u64 & W::MASK;
    if MEM {
        let address = engine.linear(op);
        W::store(engine, address, value)
    } else {
        W64::set_register(&mut engine.cpu, op.first, value);
        Ok(())
    }
}

pub(crate) fn insert<D, W: Width, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = integer::<D, W, MEM>(engine, op)?;
    let shift = u32::from(op.immediate as u8) % (128 / W::BITS) * W::BITS;
    let lane = xmm(&engine.cpu, op.second) & !(u128::from(W::MASK) << shift);
    set_xmm::<VEX>(&mut engine.cpu, op.first, lane | u128::from(value) << shift);
    Ok(())
}

pub(crate) fn movemask<D, const VEX: bool, const WIDE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = ymm(&engine.cpu, op.third);
    let count = if WIDE { 32 } else { 16 };
    let bits = (0..count).fold(0, |bits, i| bits | (element(value, 8, i) >> 7) << i);
    W64::set_register(&mut engine.cpu, op.first, bits);
    Ok(())
}

pub(crate) fn broadcast<D, W: Width, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let value = scalar::<D, MEM>(engine, op, W::BYTES as u32)? & u128::from(W::MASK);
    let lane = (0..128 / W::BITS).fold(0, |lane, i| lane | value << (i * W::BITS));
    set_ymm(
        &mut engine.cpu,
        op.first,
        [lane, if WIDE { lane } else { 0 }],
    );
    Ok(())
}

pub(crate) fn broadcast_lane<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let value = read_m128::<D, false>(engine, op)?;
    set_ymm(&mut engine.cpu, op.first, [value, value]);
    Ok(())
}

pub(crate) fn insert_lane<D, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let lane = src128::<D, MEM, false>(engine, op)?;
    let mut value = ymm(&engine.cpu, op.second);
    value[usize::from(op.immediate as u8 & 1)] = lane;
    set_ymm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn extract_lane<D, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let value = ymm(&engine.cpu, op.third)[usize::from(op.immediate as u8 & 1)];
    if MEM {
        write_m128::<D, false>(engine, op, value)
    } else {
        set_xmm::<true>(&mut engine.cpu, op.first, value);
        Ok(())
    }
}

pub(crate) fn mask_move<D, const VEX: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let (value, mask) = (xmm(&engine.cpu, op.second), xmm(&engine.cpu, op.third));
    let address = engine.linear(op);
    engine.check_access(address, 16, true)?;
    let linear = engine.cpu.linear_mask;
    for i in (0..16u32).filter(|i| (mask >> (8 * i + 7)) & 1 != 0) {
        W8::store(
            engine,
            address.wrapping_add(i.into()) & linear,
            (value >> (8 * i)) as u64,
        )?;
    }
    Ok(())
}

pub(crate) fn mask_load<D, W: Width, const WIDE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let mask = ymm(&engine.cpu, op.second);
    let address = engine.linear(op);
    let mut value = [0; 2];
    for i in 0..if WIDE { 256 } else { 128 } / W::BITS {
        if W::sign(element(mask, W::BITS, i)) {
            let loaded = W::load(engine, address.wrapping_add(u64::from(i) * W::BYTES))?;
            set_element(&mut value, W::BITS, i, loaded);
        }
    }
    set_ymm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn mask_store<D, W: Width, const WIDE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let (mask, value) = (ymm(&engine.cpu, op.second), ymm(&engine.cpu, op.third));
    let address = engine.linear(op);
    let lane = |i: u32| address.wrapping_add(u64::from(i) * W::BYTES);
    let active =
        (0..if WIDE { 256 } else { 128 } / W::BITS).filter(|&i| W::sign(element(mask, W::BITS, i)));
    for i in active.clone() {
        engine.check_access(lane(i), W::BYTES as usize, true)?;
    }
    for i in active {
        W::store(engine, lane(i), element(value, W::BITS, i))?;
    }
    Ok(())
}

pub(crate) fn gather<D, E: Width, I: Width, const WIDE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let memory = op.memory;
    let (target, index, selector) = (op.first, memory.index, op.third);
    if target == index || target == selector || index == selector {
        return Err(engine.interrupt(INVALID_OPCODE));
    }
    let cpu = &engine.cpu;
    let base = memory
        .displacement
        .wrapping_add(cpu.regs[(memory.base & 31) as usize]);
    let segment = cpu.bases[(memory.segment & 7) as usize];
    let (indices, enabled) = (ymm(cpu, index), ymm(cpu, selector));
    let count = if WIDE { 256 } else { 128 } / E::BITS.max(I::BITS);
    for i in (0..count).filter(|&i| E::sign(element(enabled, E::BITS, i))) {
        let offset = (I::signed(element(indices, I::BITS, i)) as u64) << memory.scale;
        let address = (base.wrapping_add(offset) & memory.mask).wrapping_add(segment)
            & engine.cpu.linear_mask;
        let loaded = E::load(engine, address)?;
        let registers = &mut engine.cpu.zmm;
        let slot = registers[usize::from(target & 15)]
            .first_chunk_mut::<2>()
            .unwrap();
        set_element(slot, E::BITS, i, loaded);
        let slot = registers[usize::from(selector & 15)]
            .first_chunk_mut::<2>()
            .unwrap();
        set_element(slot, E::BITS, i, 0);
    }
    set_ymm(&mut engine.cpu, selector, [0, 0]);
    let used = count * E::BITS;
    let value = ymm(&engine.cpu, target);
    let trimmed = if used < 256 {
        [value[0] & u128::MAX >> (128 - used), 0]
    } else {
        value
    };
    set_ymm(&mut engine.cpu, target, trimmed);
    Ok(())
}
