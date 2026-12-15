use super::{active, commit, elements, generate, get, load, set, sx, width};
use crate::arch::flags::mask;
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width, W64};
use crate::interpret::simd::{
    clip, evex_fetch, evex_put, evex_store_masked, evex_tuple, evex_zeroing, from_bytes,
    require_avx512, to_bytes, xmm, zmm, GENERAL_PROTECTION,
};

pub(crate) fn store<D, const BITS: u32, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let bytes = 16 << width(op);
    let address = engine.linear(op);
    let enabled = active(&engine.cpu, op.evex, elements(op, BITS));
    if ALIGNED && enabled != 0 && address & (bytes as u64 - 1) != 0 {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    let data = to_bytes(zmm(&engine.cpu, op.third));
    evex_store_masked(engine, address, &data[..bytes], BITS as usize / 8, enabled)
}

pub(crate) fn load_scalar<D, W: Width, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let value = if MEM {
        let address = engine.linear(op);
        W::load(engine, address)?
    } else {
        W::register(&engine.cpu, op.third)
    };
    engine.cpu.zmm[(op.first & 31) as usize] = [value.into(), 0, 0, 0];
    Ok(())
}

pub(crate) fn extract<D, W: Width, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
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

pub(crate) fn insert<D, W: Width, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let value = if MEM {
        let address = engine.linear(op);
        W::load(engine, address)?
    } else {
        W::register(&engine.cpu, op.third) & W::MASK
    };
    let shift = u32::from(op.immediate as u8) % (128 / W::BITS) * W::BITS;
    let lane = xmm(&engine.cpu, op.second) & !(u128::from(W::MASK) << shift);
    engine.cpu.zmm[(op.first & 31) as usize] = [lane | u128::from(value) << shift, 0, 0, 0];
    Ok(())
}

pub(crate) fn narrow<D, const FROM: u32, const TO: u32, const MODE: u8, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = elements(op, FROM);
    let source = zmm(&engine.cpu, op.third);
    let value = generate(TO, count, |i| {
        let x = get(&source, FROM, i);
        match MODE {
            1 => {
                let limit = 1 << (TO - 1);
                sx(x, FROM).clamp(-limit, limit - 1) as u64
            }
            2 => x.min(mask(TO)),
            _ => x,
        }
    });
    let enabled = active(&engine.cpu, op.evex, count);
    if MEM {
        let address = engine.linear(op);
        let bytes = (count * TO / 8) as usize;
        evex_store_masked(
            engine,
            address,
            &to_bytes(value)[..bytes],
            TO as usize / 8,
            enabled,
        )
    } else {
        let old = zmm(&engine.cpu, op.first);
        commit(&mut engine.cpu, op, TO, count, value, old);
        Ok(())
    }
}

pub(crate) fn extend<D, const FROM: u32, const TO: u32, const SIGNED: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = elements(op, TO);
    let source = if MEM {
        let enabled = active(&engine.cpu, op.evex, count);
        let bytes = (count * FROM / 8) as usize;
        load(engine, op, bytes, FROM as usize / 8, enabled, false)?
    } else {
        zmm(&engine.cpu, op.third)
    };
    let value = generate(TO, count, |i| {
        let x = get(&source, FROM, i);
        if SIGNED {
            sx(x, FROM) as u64
        } else {
            x
        }
    });
    let old = zmm(&engine.cpu, op.first);
    commit(&mut engine.cpu, op, TO, count, value, old);
    Ok(())
}

pub(crate) fn broadcast<D, const BITS: u32, const GPR: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = elements(op, BITS);
    let value = if MEM {
        let enabled = u64::from(active(&engine.cpu, op.evex, count) != 0);
        let size = BITS as usize / 8;
        get(&load(engine, op, size, size, enabled, false)?, BITS, 0)
    } else if GPR {
        engine.cpu.regs[(op.third & 31) as usize]
    } else {
        xmm(&engine.cpu, op.third) as u64
    };
    let old = zmm(&engine.cpu, op.first);
    commit(
        &mut engine.cpu,
        op,
        BITS,
        count,
        generate(BITS, count, |_| value),
        old,
    );
    Ok(())
}

pub(crate) fn broadcast_block<D, const BLOCK: usize, const BITS: u32, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = elements(op, BITS);
    let block = if MEM {
        let size = BITS as usize / 8;
        let tuple = evex_tuple(active(&engine.cpu, op.evex, count), BLOCK / size);
        load(engine, op, BLOCK, size, tuple, false)?
    } else {
        zmm(&engine.cpu, op.third)
    };
    let bytes = to_bytes(block);
    let value = from_bytes(&std::array::from_fn::<u8, 64, _>(|i| bytes[i % BLOCK]));
    let old = zmm(&engine.cpu, op.first);
    commit(&mut engine.cpu, op, BITS, count, value, old);
    Ok(())
}

pub(crate) fn insert_block<D, const BLOCK: usize, const BITS: u32, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let chunk = if MEM {
        load(engine, op, BLOCK, BLOCK, 1, false)?
    } else {
        zmm(&engine.cpu, op.third)
    };
    let cpu = &mut engine.cpu;
    let mut bytes = to_bytes(zmm(cpu, op.second));
    let index = usize::from(op.immediate as u8) % ((16 << width(op)) / BLOCK);
    bytes[index * BLOCK..][..BLOCK].copy_from_slice(&to_bytes(chunk)[..BLOCK]);
    let old = zmm(cpu, op.first);
    commit(cpu, op, BITS, elements(op, BITS), from_bytes(&bytes), old);
    Ok(())
}

pub(crate) fn extract_block<D, const BLOCK: usize, const BITS: u32, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let bytes = to_bytes(zmm(&engine.cpu, op.third));
    let index = usize::from(op.immediate as u8) % ((16 << width(op)) / BLOCK);
    let chunk = &bytes[index * BLOCK..][..BLOCK];
    let count = (BLOCK * 8) as u32 / BITS;
    let enabled = active(&engine.cpu, op.evex, count);
    if MEM {
        let address = engine.linear(op);
        engine.check_access(address, BLOCK, true)?;
        evex_store_masked(engine, address, chunk, BITS as usize / 8, enabled)
    } else {
        let old = zmm(&engine.cpu, op.first);
        commit(&mut engine.cpu, op, BITS, count, from_bytes(chunk), old);
        Ok(())
    }
}

pub(crate) fn compress<D, const BITS: u32, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = elements(op, BITS);
    let enabled = active(&engine.cpu, op.evex, count);
    let source = zmm(&engine.cpu, op.third);
    let mut value = [0; 4];
    let mut packed = 0;
    for i in (0..count).filter(|i| enabled >> i & 1 != 0) {
        set(&mut value, BITS, packed, get(&source, BITS, i));
        packed += 1;
    }
    if MEM {
        if packed == 0 {
            return Ok(());
        }
        let address = engine.linear(op);
        return evex_put(
            engine,
            address,
            &to_bytes(value)[..(packed * BITS / 8) as usize],
        );
    }
    if !evex_zeroing(op.evex) {
        let old = zmm(&engine.cpu, op.first);
        for i in packed..count {
            set(&mut value, BITS, i, get(&old, BITS, i));
        }
    }
    engine.cpu.zmm[(op.first & 31) as usize] = clip(value, count * BITS);
    Ok(())
}

pub(crate) fn expand<D, const BITS: u32, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let count = elements(op, BITS);
    let enabled = active(&engine.cpu, op.evex, count);
    let source = if MEM {
        let mut buffer = [0; 64];
        let bytes = (enabled.count_ones() * BITS / 8) as usize;
        if bytes != 0 {
            let address = engine.linear(op);
            evex_fetch(engine, address, &mut buffer[..bytes])?;
        }
        from_bytes(&buffer)
    } else {
        zmm(&engine.cpu, op.third)
    };
    let mut value = if evex_zeroing(op.evex) {
        [0; 4]
    } else {
        zmm(&engine.cpu, op.first)
    };
    for (k, i) in (0..count).filter(|i| enabled >> i & 1 != 0).enumerate() {
        set(&mut value, BITS, i, get(&source, BITS, k as u32));
    }
    engine.cpu.zmm[(op.first & 31) as usize] = clip(value, count * BITS);
    Ok(())
}
