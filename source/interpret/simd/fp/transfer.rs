use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width, W64};
use crate::interpret::simd::fp::{assemble, get, map, put, source, Real};
use crate::interpret::simd::{
    from_u32x4, read_m128, read_m32, read_m64, require_avx, set_xmm, set_ymm, src128, src256,
    to_u32x4, write_m128, write_m256, xmm, ymm, INVALID_OPCODE,
};

pub(crate) const PERM2F128: u8 = 0;
pub(crate) const PERMPS: u8 = 1;
pub(crate) const PERMPD: u8 = 2;

fn lanes<T: Real, const WIDE: bool>() -> u32 {
    if WIDE {
        256 / T::BITS
    } else {
        128 / T::BITS
    }
}

pub(crate) fn store_vector<D, const ALIGNED: bool, const VEX: bool, const WIDE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    if WIDE {
        let value = ymm(&engine.cpu, op.third);
        write_m256::<D, ALIGNED>(engine, op, value)
    } else {
        let value = xmm(&engine.cpu, op.third);
        write_m128::<D, ALIGNED>(engine, op, value)
    }
}

pub(crate) fn extract<D, T: Real, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = T::lane(xmm(&engine.cpu, op.third), op.immediate as u32);
    if MEM {
        let address = engine.linear(op);
        value.store(engine, address)
    } else {
        W64::set_register(&mut engine.cpu, op.first, value.raw() as u64);
        Ok(())
    }
}

pub(crate) fn load_scalar<D, T: Real, const VEX: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = source::<D, T, true>(engine, op)?;
    set_xmm::<VEX>(&mut engine.cpu, op.first, value.raw());
    Ok(())
}

pub(crate) fn load_high<D, const VEX: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let high = read_m64(engine, op)?;
    let low = xmm(&engine.cpu, op.second) as u64;
    set_xmm::<VEX>(
        &mut engine.cpu,
        op.first,
        u128::from(high) << 64 | u128::from(low),
    );
    Ok(())
}

pub(crate) fn movmsk<D, T: Real, const VEX: bool, const WIDE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let source = ymm(&engine.cpu, op.third);
    let bits = (0..lanes::<T, WIDE>()).fold(0, |bits, index| {
        bits | u64::from(get::<T>(source, index).sign()) << index
    });
    W64::set_register(&mut engine.cpu, op.first, bits);
    Ok(())
}

pub(crate) fn mask_load<D, T: Real, const WIDE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let mask = ymm(&engine.cpu, op.second);
    let base = engine.linear(op);
    let mut value = [0; 2];
    for index in 0..lanes::<T, WIDE>() {
        if get::<T>(mask, index).sign() {
            let address =
                base.wrapping_add(u64::from(index * T::BITS / 8)) & engine.cpu.linear_mask;
            put(&mut value, index, T::load(engine, address)?);
        }
    }
    set_ymm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn mask_store<D, T: Real, const WIDE: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let mask = ymm(&engine.cpu, op.second);
    let value = ymm(&engine.cpu, op.third);
    let (base, linear_mask) = (engine.linear(op), engine.cpu.linear_mask);
    let active = (0..lanes::<T, WIDE>()).filter(|&index| get::<T>(mask, index).sign());
    let address = |index: u32| base.wrapping_add(u64::from(index * T::BITS / 8)) & linear_mask;
    for index in active.clone() {
        engine.check_access(address(index), (T::BITS / 8) as usize, true)?;
    }
    for index in active {
        get::<T>(value, index).store(engine, address(index))?;
    }
    Ok(())
}

pub(crate) fn broadcast<D, T: Real, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let lane = source::<D, T, MEM>(engine, op)?;
    let value = map(|_| lane);
    set_ymm(
        &mut engine.cpu,
        op.first,
        [value, if WIDE { value } else { 0 }],
    );
    Ok(())
}

pub(crate) fn broadcast128<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let value = read_m128::<D, false>(engine, op)?;
    set_ymm(&mut engine.cpu, op.first, [value, value]);
    Ok(())
}

pub(crate) fn insert_ps<D, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let imm8 = op.immediate as u8;
    let value = if MEM {
        read_m32(engine, op)?
    } else {
        u32::lane(xmm(&engine.cpu, op.third), u32::from(imm8 >> 6))
    };
    let mut lanes = to_u32x4(xmm(&engine.cpu, op.second));
    lanes[usize::from(imm8 >> 4 & 3)] = value;
    for (index, lane) in lanes.iter_mut().enumerate() {
        if imm8 >> index & 1 != 0 {
            *lane = 0;
        }
    }
    set_xmm::<VEX>(&mut engine.cpu, op.first, from_u32x4(lanes));
    Ok(())
}

pub(crate) fn insert128<D, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let value = src128::<D, MEM, false>(engine, op)?;
    let mut target = ymm(&engine.cpu, op.second);
    target[(op.immediate & 1) as usize] = value;
    set_ymm(&mut engine.cpu, op.first, target);
    Ok(())
}

pub(crate) fn extract128<D, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let value = ymm(&engine.cpu, op.third)[(op.immediate & 1) as usize];
    if MEM {
        write_m128::<D, false>(engine, op, value)
    } else {
        set_xmm::<true>(&mut engine.cpu, op.first, value);
        Ok(())
    }
}

pub(crate) fn permute<D, const K: u8, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let b = src256::<D, MEM, false>(engine, op)?;
    let a = ymm(&engine.cpu, op.second);
    let imm8 = op.immediate as u32;
    let value = match K {
        PERM2F128 => {
            let pick = |control: u32| {
                if control & 8 != 0 {
                    0
                } else {
                    [a[0], a[1], b[0], b[1]][(control & 3) as usize]
                }
            };
            [pick(imm8), pick(imm8 >> 4)]
        }
        PERMPS => assemble(8, |index| get::<u32>(b, get::<u32>(a, index) & 7)),
        _ => assemble(4, |index| get::<u64>(b, imm8 >> (2 * index) & 3)),
    };
    set_ymm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn gather<D, T: Real, const QUAD: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let memory = op.memory;
    let (target, mask) = (op.first, op.third);
    if target == memory.index || target == mask || memory.index == mask {
        return Err(engine.interrupt(INVALID_OPCODE));
    }
    let cpu = &engine.cpu;
    let count = u32::from(op.extra);
    let indices = ymm(cpu, memory.index);
    let base = memory
        .displacement
        .wrapping_add(cpu.regs[(memory.base & 31) as usize]);
    let segment = cpu.bases[(memory.segment & 7) as usize];
    for index in 0..count {
        if !get::<T>(ymm(&engine.cpu, mask), index).sign() {
            continue;
        }
        let offset = if QUAD {
            get::<u64>(indices, index)
        } else {
            get::<u32>(indices, index) as i32 as u64
        };
        let effective = base.wrapping_add(offset << memory.scale) & memory.mask;
        let address = effective.wrapping_add(segment) & engine.cpu.linear_mask;
        let lane = T::load(engine, address)?;
        let registers = &mut engine.cpu.zmm;
        let slot = registers[usize::from(target & 15)]
            .first_chunk_mut::<2>()
            .unwrap();
        put(slot, index, lane);
        let slot = registers[usize::from(mask & 15)]
            .first_chunk_mut::<2>()
            .unwrap();
        put(slot, index, T::cast(0));
    }
    let value = ymm(&engine.cpu, target);
    let value = match count * T::BITS {
        64 => [value[0] as u64 as u128, 0],
        128 => [value[0], 0],
        _ => value,
    };
    set_ymm(&mut engine.cpu, target, value);
    set_ymm(&mut engine.cpu, mask, [0; 2]);
    Ok(())
}

pub(crate) fn zero<D, const ALL: bool>(engine: &mut Engine<D>, _op: &Op<D>) -> Outcome {
    require_avx(engine)?;
    let count = if engine.cpu.bits == 64 { 16 } else { 8 };
    for register in &mut engine.cpu.zmm[..count] {
        if ALL {
            *register = [0; 4];
        } else {
            register[1] = 0;
            register[2] = 0;
            register[3] = 0;
        }
    }
    Ok(())
}
