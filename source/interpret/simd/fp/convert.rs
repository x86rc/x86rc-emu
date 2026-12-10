use crate::arch::float::{f16_to_f32, f32_to_f16, f32_to_f64, f64_to_f32, i32_to_f64};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width, W64};
use crate::interpret::simd::fp::{assemble, get, merge, source, vector, Real};
use crate::interpret::simd::{
    commit_mxcsr, mxcsr_scratch, read_m32, read_m64, require_avx, set_xmm, set_ymm, src128, src64,
    xmm, ymm,
};

pub(crate) const PS2PD: u8 = 0;
pub(crate) const DQ2PD: u8 = 1;
pub(crate) const PH2PS: u8 = 2;
pub(crate) const DUP: u8 = 3;
pub(crate) const PD2PS: u8 = 4;
pub(crate) const PD2DQ: u8 = 5;
pub(crate) const TPD2DQ: u8 = 6;

pub(crate) fn widen<D, const K: u8, const WIDE: bool, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let source = if WIDE {
        src128::<D, MEM, false>(engine, op)?
    } else {
        src64::<D, MEM>(engine, op)?.into()
    };
    let count = if WIDE { 4 } else { 2 };
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let value = match K {
        PS2PD => assemble(count, |index| {
            f32_to_f64(u32::lane(source, index), &mut mxcsr)
        }),
        DQ2PD => assemble(count, |index| {
            i32_to_f64(u32::lane(source, index) as i32, &mut mxcsr)
        }),
        PH2PS => assemble(2 * count, |index| {
            f16_to_f32((source >> (16 * index)) as u16, &mut mxcsr)
        }),
        _ => [source << 64 | source, 0],
    };
    commit_mxcsr(engine, mxcsr)?;
    if WIDE {
        set_ymm(&mut engine.cpu, op.first, value);
    } else {
        set_xmm::<VEX>(&mut engine.cpu, op.first, value[0]);
    }
    Ok(())
}

pub(crate) fn narrow<
    D,
    const K: u8,
    const VEX: bool,
    const WIDE: bool,
    const MEM: bool,
    const ALIGNED: bool,
>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let source = vector::<D, WIDE, MEM, ALIGNED>(engine, op)?;
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let [value, _] = assemble(if WIDE { 4 } else { 2 }, |index| {
        let lane = get::<u64>(source, index);
        match K {
            PD2PS => f64_to_f32(lane, &mut mxcsr),
            _ => lane.to_int(false, K == TPD2DQ, &mut mxcsr) as u32,
        }
    });
    commit_mxcsr(engine, mxcsr)?;
    set_xmm::<VEX>(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn to_half<D, const WIDE: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx(engine)?;
    let source = ymm(&engine.cpu, op.third);
    let imm8 = op.immediate as u8;
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let value = (0..if WIDE { 8 } else { 4 }).fold(0, |value, index| {
        let half = f32_to_f16(get(source, index), imm8, &mut mxcsr);
        value | u128::from(half) << (16 * index)
    });
    if !MEM {
        commit_mxcsr(engine, mxcsr)?;
        set_xmm::<true>(&mut engine.cpu, op.first, value);
        return Ok(());
    }
    let address = engine.linear(op);
    let size = if WIDE { 16 } else { 8 };
    engine.check_access(address, size, true)?;
    commit_mxcsr(engine, mxcsr)?;
    if WIDE {
        engine.write(address, value.to_le_bytes(), value as u64)
    } else {
        engine.write(address, (value as u64).to_le_bytes(), value as u64)
    }
}

pub(crate) fn cvt_scalar<D, const DOUBLE: bool, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let upper = xmm(&engine.cpu, op.second);
    let value = if DOUBLE {
        merge(
            upper,
            f64_to_f32(source::<D, u64, MEM>(engine, op)?, &mut mxcsr),
        )
    } else {
        merge(
            upper,
            f32_to_f64(source::<D, u32, MEM>(engine, op)?, &mut mxcsr),
        )
    };
    commit_mxcsr(engine, mxcsr)?;
    set_xmm::<VEX>(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn from_int<D, T: Real, const QUAD: bool, const VEX: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let raw = match (MEM, QUAD) {
        (true, true) => read_m64(engine, op)?,
        (true, false) => read_m32(engine, op)?.into(),
        _ => W64::register(&engine.cpu, op.third),
    };
    let value = if QUAD {
        raw as i64
    } else {
        i64::from(raw as i32)
    };
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let result = merge(xmm(&engine.cpu, op.second), T::from_int(value, &mut mxcsr));
    commit_mxcsr(engine, mxcsr)?;
    set_xmm::<VEX>(&mut engine.cpu, op.first, result);
    Ok(())
}

pub(crate) fn to_int<
    D,
    T: Real,
    const TRUNCATE: bool,
    const QUAD: bool,
    const VEX: bool,
    const MEM: bool,
>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    if VEX {
        require_avx(engine)?;
    }
    let value = source::<D, T, MEM>(engine, op)?;
    let mut mxcsr = mxcsr_scratch(&engine.cpu);
    let result = value.to_int(QUAD, TRUNCATE, &mut mxcsr);
    commit_mxcsr(engine, mxcsr)?;
    W64::set_register(&mut engine.cpu, op.first, result);
    Ok(())
}
