use crate::arch::float::{
    f16_to_f32, f32_to_f16, f32_to_f64, f32_to_i32, f32_to_i64, f64_to_f32, f64_to_i32, f64_to_i64,
    i32_to_f32, i32_to_f64, i64_to_f32, i64_to_f64,
};
use crate::arch::float512::{
    f32_to_bf16, f32_to_u32, f32_to_u64, f64_to_u32, f64_to_u64, u32_to_f32, u32_to_f64,
    u64_to_f32, u64_to_f64,
};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::Outcome;
use crate::interpret::simd::evex_fp::{raw, set, splat};
use crate::interpret::simd::{
    commit_mxcsr_evex, evex_broadcast, evex_full, evex_load_masked, evex_mask_bits, evex_sae,
    evex_store_masked, evex_zeroing, mxcsr_evex, require_avx512, set_zmm, to_bytes, zmm,
};

pub(crate) const F16: u8 = 0;
pub(crate) const BF16: u8 = 1;
pub(crate) const F32: u8 = 2;
pub(crate) const F64: u8 = 3;
pub(crate) const I32: u8 = 4;
pub(crate) const U32: u8 = 5;
pub(crate) const I64: u8 = 6;
pub(crate) const U64: u8 = 7;
pub(crate) const PAIR: u8 = 8;

pub(crate) const fn size(kind: u8) -> usize {
    match kind {
        F16 | BF16 => 2,
        F32 | I32 | U32 | PAIR => 4,
        _ => 8,
    }
}

fn cvt<const FROM: u8, const TO: u8, const TRUNC: bool>(x: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    match (FROM, TO) {
        (F16, _) => f16_to_f32(x as u16, mxcsr).into(),
        (_, F16) => f32_to_f16(x as u32, imm8, mxcsr).into(),
        (_, BF16) => f32_to_bf16(x as u32).into(),
        (F32, F64) => f32_to_f64(x as u32, mxcsr),
        (F64, F32) => f64_to_f32(x, mxcsr).into(),
        (I32, F32) => i32_to_f32(x as i32, mxcsr).into(),
        (U32, F32) => u32_to_f32(x as u32, mxcsr).into(),
        (I64, F32) => i64_to_f32(x as i64, mxcsr).into(),
        (U64, F32) => u64_to_f32(x, mxcsr).into(),
        (I32, F64) => i32_to_f64(x as i32, mxcsr),
        (U32, F64) => u32_to_f64(x as u32, mxcsr),
        (I64, F64) => i64_to_f64(x as i64, mxcsr),
        (U64, F64) => u64_to_f64(x, mxcsr),
        (F32, I32) => (f32_to_i32(x as u32, TRUNC, mxcsr) as u32).into(),
        (F32, U32) => f32_to_u32(x as u32, TRUNC, mxcsr).into(),
        (F32, I64) => f32_to_i64(x as u32, TRUNC, mxcsr) as u64,
        (F32, U64) => f32_to_u64(x as u32, TRUNC, mxcsr),
        (F64, I32) => (f64_to_i32(x, TRUNC, mxcsr) as u32).into(),
        (F64, U32) => f64_to_u32(x, TRUNC, mxcsr).into(),
        (F64, I64) => f64_to_i64(x, TRUNC, mxcsr) as u64,
        _ => f64_to_u64(x, TRUNC, mxcsr),
    }
}

pub(crate) fn convert<D, const FROM: u8, const TO: u8, const TRUNC: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let (count, from, to) = (usize::from(op.extra), size(FROM), size(TO));
    let active = evex_mask_bits(&engine.cpu, op.evex) & evex_full(count);
    let elements = if FROM == PAIR { count / 2 } else { count };
    let b = if !MEM {
        zmm(&engine.cpu, op.third)
    } else if FROM != PAIR && active == 0 {
        [0; 4]
    } else {
        let address = engine.linear(op);
        if evex_broadcast(op.evex) {
            let lane = evex_load_masked(engine, address, from, 1, 1)?;
            splat(raw(&lane, 0, from), from, elements)
        } else if FROM == PAIR {
            evex_load_masked(engine, address, from, elements, evex_full(elements))?
        } else {
            evex_load_masked(engine, address, from, count, active)?
        }
    };
    let cpu = &engine.cpu;
    let (a, d) = (zmm(cpu, op.second), zmm(cpu, op.first));
    let (zeroing, mut mxcsr) = (evex_zeroing(op.evex), mxcsr_evex(cpu, op.evex));
    let mut value = [0; 4];
    for index in 0..count {
        let lane = if active >> index & 1 != 0 {
            let x = if index < elements {
                raw(&b, index, from)
            } else {
                raw(&a, index - elements, from)
            };
            cvt::<FROM, TO, TRUNC>(x, op.immediate as u8, &mut mxcsr)
        } else if zeroing {
            continue;
        } else {
            raw(&d, index, to)
        };
        set(&mut value, index, to, lane);
    }
    commit_mxcsr_evex(engine, mxcsr, op.evex)?;
    set_zmm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn half_store<D>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let count = usize::from(op.extra);
    let active = evex_mask_bits(&engine.cpu, op.evex) & evex_full(count);
    let b = zmm(&engine.cpu, op.third);
    let mut mxcsr = mxcsr_evex(&engine.cpu, op.evex);
    let mut value = [0; 4];
    for index in (0..count).filter(|index| active >> index & 1 != 0) {
        let lane = cvt::<F32, F16, false>(raw(&b, index, 4), op.immediate as u8, &mut mxcsr);
        set(&mut value, index, 2, lane);
    }
    if evex_sae(op.evex) || mxcsr & !(engine.cpu.mxcsr >> 7) & 0x3F == 0 {
        let address = engine.linear(op);
        evex_store_masked(engine, address, &to_bytes(value)[..count * 2], 2, active)?;
    }
    commit_mxcsr_evex(engine, mxcsr, op.evex)
}

pub(crate) fn scalar_convert<D, const FROM: u8, const TO: u8, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let active = evex_mask_bits(&engine.cpu, op.evex) & 1 != 0;
    let x = if !active {
        0
    } else if MEM {
        let address = engine.linear(op);
        raw(
            &evex_load_masked(engine, address, size(FROM), 1, 1)?,
            0,
            size(FROM),
        )
    } else if FROM >= I32 {
        engine.cpu.regs[(op.third & 31) as usize]
    } else {
        raw(&zmm(&engine.cpu, op.third), 0, size(FROM))
    };
    let cpu = &engine.cpu;
    let (a, d) = (zmm(cpu, op.second), zmm(cpu, op.first));
    let mut mxcsr = mxcsr_evex(cpu, op.evex);
    let lane = if active {
        cvt::<FROM, TO, false>(x, 0, &mut mxcsr)
    } else if evex_zeroing(op.evex) {
        0
    } else {
        raw(&d, 0, size(TO))
    };
    commit_mxcsr_evex(engine, mxcsr, op.evex)?;
    let mut value = [a[0], 0, 0, 0];
    set(&mut value, 0, size(TO), lane);
    set_zmm(&mut engine.cpu, op.first, value);
    Ok(())
}

pub(crate) fn to_gpr<D, const FROM: u8, const TO: u8, const TRUNC: bool, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let x = if MEM {
        let address = engine.linear(op);
        evex_load_masked(engine, address, size(FROM), 1, 1)?
    } else {
        zmm(&engine.cpu, op.third)
    };
    let mut mxcsr = mxcsr_evex(&engine.cpu, op.evex);
    let value = cvt::<FROM, TO, TRUNC>(raw(&x, 0, size(FROM)), 0, &mut mxcsr);
    commit_mxcsr_evex(engine, mxcsr, op.evex)?;
    engine.cpu.regs[(op.first & 31) as usize] = value;
    Ok(())
}
