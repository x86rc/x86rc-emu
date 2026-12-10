use crate::arch::flags::{LazyFlags, CARRY, ZERO};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width};
use crate::interpret::simd::{
    evex_broadcast, evex_load_masked, evex_mask_bits, evex_zeroing, from_bytes, read_m128,
    read_m256, read_m64, require_avx, require_avx512, set_xmm, set_zmm, to_bytes, zmm,
};

pub(crate) const K: u8 = 0;
pub(crate) const GPR: u8 = 1;
pub(crate) const MEMORY: u8 = 2;

pub(crate) const ADD: u8 = 0;
pub(crate) const AND: u8 = 1;
pub(crate) const ANDN: u8 = 2;
pub(crate) const OR: u8 = 3;
pub(crate) const XOR: u8 = 4;
pub(crate) const XNOR: u8 = 5;
pub(crate) const NOT: u8 = 6;
pub(crate) const UNPACK: u8 = 7;

pub(crate) const LEGACY: u8 = 0;
pub(crate) const VEX: u8 = 1;
pub(crate) const EVEX: u8 = 2;

pub(crate) const MUL: u8 = 0;
pub(crate) const AFFINE: u8 = 1;
pub(crate) const AFFINE_INVERSE: u8 = 2;

pub(crate) fn kmov<D, W: Width, const FROM: u8, const TO: u8>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let value = match FROM {
        GPR => engine.cpu.regs[(op.third & 31) as usize],
        MEMORY => {
            let address = engine.linear(op);
            W::load(engine, address)?
        }
        _ => engine.cpu.k[(op.third & 7) as usize],
    } & W::MASK;
    match TO {
        GPR => engine.cpu.regs[(op.first & 31) as usize] = value,
        MEMORY => {
            let address = engine.linear(op);
            W::store(engine, address, value)?;
        }
        _ => engine.cpu.k[(op.first & 7) as usize] = value,
    }
    Ok(())
}

pub(crate) fn kbinary<D, W: Width, const OP: u8>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let k = &mut engine.cpu.k;
    let (a, b) = (k[(op.second & 7) as usize], k[(op.third & 7) as usize]);
    let half = W::BITS / 2;
    let value = match OP {
        ADD => a.wrapping_add(b),
        AND => a & b,
        ANDN => !a & b,
        OR => a | b,
        XOR => a ^ b,
        XNOR => !(a ^ b),
        NOT => !b,
        _ => (a & W::MASK >> half) << half | (b & W::MASK >> half),
    };
    k[(op.first & 7) as usize] = value & W::MASK;
    Ok(())
}

pub(crate) fn kshift<D, W: Width, const LEFT: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let k = &mut engine.cpu.k;
    let (source, count) = (
        k[(op.third & 7) as usize] & W::MASK,
        op.immediate as u8 as u32,
    );
    k[(op.first & 7) as usize] = match count {
        _ if count >= W::BITS => 0,
        _ if LEFT => source << count & W::MASK,
        _ => source >> count,
    };
    Ok(())
}

pub(crate) fn ktest<D, W: Width, const OR_TEST: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_avx512(engine)?;
    let k = &engine.cpu.k;
    let (a, b) = (k[(op.second & 7) as usize], k[(op.third & 7) as usize]);
    let (zero, carry) = if OR_TEST {
        let value = (a | b) & W::MASK;
        (value == 0, value == W::MASK)
    } else {
        (a & b & W::MASK == 0, !a & b & W::MASK == 0)
    };
    engine.cpu.flags =
        LazyFlags::from_eflags((u64::from(zero) * ZERO) | (u64::from(carry) * CARRY));
    Ok(())
}

pub(crate) fn pmovm2<D, const BYTES: usize>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let (size, k) = (16 << op.extra, engine.cpu.k[(op.third & 7) as usize]);
    let bytes: [u8; 64] = std::array::from_fn(|i| {
        if i < size && k >> (i / BYTES) & 1 != 0 {
            0xFF
        } else {
            0
        }
    });
    set_zmm(&mut engine.cpu, op.first, from_bytes(&bytes));
    Ok(())
}

pub(crate) fn pmov2m<D, const BYTES: usize>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let bytes = to_bytes(zmm(&engine.cpu, op.third));
    engine.cpu.k[(op.first & 7) as usize] = (0..(16 << op.extra) / BYTES).fold(0, |k, i| {
        k | u64::from(bytes[i * BYTES + BYTES - 1] >> 7) << i
    });
    Ok(())
}

pub(crate) fn broadcastm<D, const BYTES: usize>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    require_avx512(engine)?;
    let k = engine.cpu.k[(op.third & 7) as usize] & if BYTES == 8 { 0xFF } else { 0xFFFF };
    let (size, value) = (16 << op.extra, k.to_le_bytes());
    let bytes: [u8; 64] = std::array::from_fn(|i| if i < size { value[i % BYTES] } else { 0 });
    set_zmm(&mut engine.cpu, op.first, from_bytes(&bytes));
    Ok(())
}

const fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0;
    while b != 0 {
        if b & 1 != 0 {
            product ^= a;
        }
        a = (a << 1) ^ if a & 0x80 != 0 { 0x1B } else { 0 };
        b >>= 1;
    }
    product
}

const INVERSE: [u8; 256] = {
    let mut table = [0; 256];
    let mut x = 0;
    while x < 256 {
        let (mut result, mut base, mut power) = (1, x as u8, 254);
        while power != 0 {
            if power & 1 != 0 {
                result = gf_mul(result, base);
            }
            base = gf_mul(base, base);
            power >>= 1;
        }
        table[x] = result;
        x += 1;
    }
    table
};

fn affine(x: u8, matrix: u64, imm: u8) -> u8 {
    (0..8).fold(0, |byte, bit| {
        let row = (matrix >> (8 * (7 - bit))) as u8;
        byte | (((row & x).count_ones() as u8 & 1) ^ (imm >> bit & 1)) << bit
    })
}

pub(crate) fn gf2p8<D, const OP: u8, const ENCODING: u8, const MEM: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    match ENCODING {
        LEGACY => {}
        VEX => require_avx(engine)?,
        _ => require_avx512(engine)?,
    }
    let size = 16 << op.extra;
    let full = u64::MAX >> (64 - size);
    let active = if ENCODING == EVEX {
        evex_mask_bits(&engine.cpu, op.evex) & full
    } else {
        full
    };
    let b = if !MEM {
        zmm(&engine.cpu, op.third)
    } else if ENCODING == EVEX && evex_broadcast(op.evex) {
        [u128::from(read_m64(engine, op)?) * (1 | 1 << 64); 4]
    } else if ENCODING == EVEX {
        let address = engine.linear(op);
        if OP == MUL {
            evex_load_masked(engine, address, 1, size, active)?
        } else {
            evex_load_masked(engine, address, size, 1, 1)?
        }
    } else {
        match (ENCODING, op.extra) {
            (LEGACY, _) => [read_m128::<D, true>(engine, op)?, 0, 0, 0],
            (_, 0) => [read_m128::<D, false>(engine, op)?, 0, 0, 0],
            _ => {
                let [low, high] = read_m256::<D, false>(engine, op)?;
                [low, high, 0, 0]
            }
        }
    };
    let cpu = &mut engine.cpu;
    let (a, b, old) = (
        to_bytes(zmm(cpu, op.second)),
        to_bytes(b),
        to_bytes(zmm(cpu, op.first)),
    );
    let (zeroing, imm) = (
        ENCODING == EVEX && evex_zeroing(op.evex),
        op.immediate as u8,
    );
    let bytes: [u8; 64] = std::array::from_fn(|i| {
        if i >= size {
            0
        } else if active >> i & 1 == 0 {
            if zeroing {
                0
            } else {
                old[i]
            }
        } else {
            let matrix = || u64::from_le_bytes(b[i & !7..(i & !7) + 8].try_into().unwrap());
            match OP {
                MUL => gf_mul(a[i], b[i]),
                AFFINE => affine(a[i], matrix(), imm),
                _ => affine(INVERSE[usize::from(a[i])], matrix(), imm),
            }
        }
    });
    if ENCODING == LEGACY {
        set_xmm::<false>(cpu, op.first, from_bytes(&bytes)[0]);
    } else {
        set_zmm(cpu, op.first, from_bytes(&bytes));
    }
    Ok(())
}
