use crate::arch::cpu::{Cpu, RAX, RBX, RCX, RDX};
use crate::arch::flags::{LazyFlags, Operation, ADJUST, CARRY, OVERFLOW, PARITY, ZERO};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Place, Source, Width};
use crate::interpret::simd::{GENERAL_PROTECTION, INVALID_OPCODE};

const FSGSBASE: u64 = 1 << 16;

fn logic<W: Width>(cpu: &mut Cpu, slot: u8, result: u64, carry: bool) {
    W::set_register(cpu, slot, result);
    cpu.flags.set(Operation::Logic, W::BITS, result, 0);
    cpu.flags.patch_carry(carry);
}

pub(crate) fn count_zeros<D, W: Width, S: Source, const LEADING: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    let value = S::read::<D, W>(engine, op)?;
    let count = if LEADING {
        value.leading_zeros() - (64 - W::BITS)
    } else {
        value.trailing_zeros().min(W::BITS)
    };
    let cpu = &mut engine.cpu;
    W::set_register(cpu, op.first, count.into());
    let kept = cpu.flags.all() & OVERFLOW;
    let flags = kept | (u64::from(value == 0) * CARRY) | (u64::from(count == 0) * ZERO);
    cpu.flags = LazyFlags::from_eflags(flags);
    Ok(())
}

pub(crate) fn and_not<D, W: Width, S: Source>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let value = S::read::<D, W>(engine, op)?;
    let cpu = &mut engine.cpu;
    let result = !W::register(cpu, op.extra) & value;
    logic::<W>(cpu, op.first, result, false);
    Ok(())
}

pub(crate) fn bit_extract<D, W: Width, S: Source>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let value = S::read::<D, W>(engine, op)?;
    let cpu = &mut engine.cpu;
    let control = W::register(cpu, op.extra);
    let (start, length) = (control & 0xFF, (control >> 8) & 0xFF);
    let shifted = if start < 64 { value >> start } else { 0 };
    let result = if length < 64 {
        shifted & ((1 << length) - 1)
    } else {
        shifted
    };
    W::set_register(cpu, op.first, result);
    let parity = u64::from((result as u8).count_ones() & 1 == 0) * PARITY;
    cpu.flags = LazyFlags::from_eflags(ADJUST | parity | (u64::from(result == 0) * ZERO));
    Ok(())
}

pub(crate) fn lowest_bit<D, W: Width, S: Source, const KIND: u8>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    let value = S::read::<D, W>(engine, op)?;
    let (result, carry) = match KIND {
        0 => (value.isolate_lowest_one(), value != 0),
        1 => (value ^ value.wrapping_sub(1), value == 0),
        _ => (value & value.wrapping_sub(1), value == 0),
    };
    logic::<W>(&mut engine.cpu, op.first, result & W::MASK, carry);
    Ok(())
}

pub(crate) fn zero_high<D, W: Width, S: Source>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let value = S::read::<D, W>(engine, op)?;
    let cpu = &mut engine.cpu;
    let index = W::register(cpu, op.extra) & 0xFF;
    let beyond = index >= u64::from(W::BITS);
    let result = if beyond {
        value
    } else {
        value & ((1 << index) - 1)
    };
    logic::<W>(cpu, op.first, result, beyond);
    Ok(())
}

pub(crate) fn multiply_pair<D, W: Width, S: Source>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let factor = S::read::<D, W>(engine, op)?;
    let cpu = &mut engine.cpu;
    let product = u128::from(W::register(cpu, RDX)) * u128::from(factor);
    W::set_register(cpu, op.extra, product as u64);
    W::set_register(cpu, op.first, (product >> W::BITS) as u64);
    Ok(())
}

pub(crate) fn gather_bits<D, W: Width, S: Source, const EXTRACT: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    let mut mask = S::read::<D, W>(engine, op)?;
    let cpu = &mut engine.cpu;
    let source = W::register(cpu, op.extra);
    let (mut result, mut bit) = (0, 1u64);
    while mask != 0 {
        let lowest = mask.isolate_lowest_one();
        let (from, to) = if EXTRACT {
            (lowest, bit)
        } else {
            (bit, lowest)
        };
        if source & from != 0 {
            result |= to;
        }
        mask ^= lowest;
        bit <<= 1;
    }
    W::set_register(cpu, op.first, result);
    Ok(())
}

pub(crate) fn rotate_right<D, W: Width, S: Source>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let value = S::read::<D, W>(engine, op)?;
    let count = op.immediate as u32 & (W::BITS - 1);
    let result = if count == 0 {
        value
    } else {
        (value >> count) | (value << (W::BITS - count))
    };
    W::set_register(&mut engine.cpu, op.first, result);
    Ok(())
}

pub(crate) fn shift_plain<D, W: Width, S: Source, const KIND: u8>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    let value = S::read::<D, W>(engine, op)?;
    let cpu = &mut engine.cpu;
    let count = W::register(cpu, op.extra) & u64::from(W::BITS - 1);
    let result = match KIND {
        0 => (W::signed(value) >> count) as u64,
        1 => value << count,
        _ => value >> count,
    };
    W::set_register(cpu, op.first, result);
    Ok(())
}

pub(crate) fn add_chain<D, W: Width, S: Source, const OVERFLOW_CHAIN: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    let right = S::read::<D, W>(engine, op)?;
    let cpu = &mut engine.cpu;
    let carry = if OVERFLOW_CHAIN {
        cpu.flags.all() & OVERFLOW != 0
    } else {
        cpu.flags.carry()
    };
    let sum = u128::from(W::register(cpu, op.first)) + u128::from(right) + u128::from(carry);
    W::set_register(cpu, op.first, sum as u64);
    let out = sum >> W::BITS != 0;
    if OVERFLOW_CHAIN {
        let carry = cpu.flags.carry();
        cpu.flags.patch_carry_overflow(carry, out);
    } else {
        cpu.flags.patch_carry(out);
    }
    Ok(())
}

pub(crate) fn move_swapped<D, W: Width, P: Place, S: Source>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    let value = S::read::<D, W>(engine, op)?;
    let location = P::locate(engine, op);
    P::write::<D, W>(engine, op, location, value.swap_bytes() >> (64 - W::BITS))
}

pub(crate) fn compare_exchange_pair<D, W: Width>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let address = engine.linear(op);
    let old = if W::BITS == 64 {
        if address & 15 != 0 {
            return Err(engine.interrupt(GENERAL_PROTECTION));
        }
        u128::from_le_bytes(engine.read(address)?)
    } else {
        u128::from(u64::from_le_bytes(engine.read(address)?))
    };
    let pair = |cpu: &Cpu, high, low| {
        (u128::from(W::register(cpu, high)) << W::BITS) | u128::from(W::register(cpu, low))
    };
    let equal = old == pair(&engine.cpu, RDX, RAX);
    let stored = if equal {
        pair(&engine.cpu, RCX, RBX)
    } else {
        old
    };
    if W::BITS == 64 {
        engine.write(address, stored.to_le_bytes(), stored as u64)?;
    } else {
        engine.write(address, (stored as u64).to_le_bytes(), stored as u64)?;
    }
    let cpu = &mut engine.cpu;
    if !equal {
        W::set_register(cpu, RAX, old as u64);
        W::set_register(cpu, RDX, (old >> W::BITS) as u64);
    }
    let flags = (cpu.flags.all() & !ZERO) | (u64::from(equal) * ZERO);
    cpu.flags = LazyFlags::from_eflags(flags);
    Ok(())
}

fn require_fsgsbase<D>(engine: &mut Engine<D>) -> Outcome {
    if engine.cpu.control[4] & FSGSBASE == 0 {
        return Err(engine.interrupt(INVALID_OPCODE));
    }
    Ok(())
}

pub(crate) fn read_base<D, W: Width, const SEGMENT: usize>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_fsgsbase(engine)?;
    let base = engine.cpu.segments[SEGMENT].base;
    W::set_register(&mut engine.cpu, op.first, base);
    Ok(())
}

pub(crate) fn write_base<D, W: Width, const SEGMENT: usize>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Outcome {
    require_fsgsbase(engine)?;
    let value = W::register(&engine.cpu, op.first);
    if ((value << 16) as i64 >> 16) as u64 != value {
        return Err(engine.interrupt(GENERAL_PROTECTION));
    }
    engine.cpu.segments[SEGMENT].base = value;
    engine.cpu.bases[SEGMENT] = value;
    Ok(())
}

pub(crate) fn random<D, W: Width>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let cpu = &mut engine.cpu;
    cpu.rng = cpu.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = cpu.rng;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    W::set_register(cpu, op.first, value ^ (value >> 31));
    cpu.flags = LazyFlags::from_eflags(CARRY);
    Ok(())
}
