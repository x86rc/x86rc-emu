use super::integer;
use crate::arch::flags::{LazyFlags, ZERO};
use crate::engine::block::Op;
use crate::engine::Engine;
use crate::interpret::operand::{Outcome, Width, W32, W64};

const CASTAGNOLI: u64 = 0x82F6_3B78;

pub(crate) fn crc32<D, W: Width, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let value = integer::<D, W, MEM>(engine, op)?;
    let crc = (0..W::BITS).fold(W32::register(&engine.cpu, op.first), |crc, i| {
        (crc >> 1) ^ (CASTAGNOLI * ((crc ^ (value >> i)) & 1))
    });
    W64::set_register(&mut engine.cpu, op.first, crc);
    Ok(())
}

pub(crate) fn popcnt<D, W: Width, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Outcome {
    let value = integer::<D, W, MEM>(engine, op)?;
    W::set_register(&mut engine.cpu, op.first, value.count_ones().into());
    engine.cpu.flags = LazyFlags::from_eflags(u64::from(value == 0) * ZERO);
    Ok(())
}
