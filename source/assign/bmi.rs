use iced_x86::{Instruction, Mnemonic as M};

use crate::arch::register::{SEGMENT_FS, SEGMENT_GS};
use crate::assign::operand::{by_source, by_width, Kind};
use crate::assign::Flow;
use crate::engine::block::{Handler, Op};
use crate::interpret::arithmetic::bmi::{
    add_chain, and_not, bit_extract, compare_exchange_pair, count_zeros, gather_bits, lowest_bit,
    move_swapped, multiply_pair, random, read_base, rotate_right, shift_plain, write_base,
    zero_high,
};
use crate::interpret::operand::{
    FromImmediate, FromMemory, FromRegister, InMemory, InRegister, W16, W32, W64, W8,
};

pub(super) fn assign<D>(
    instruction: &Instruction,
    kinds: [Kind; 3],
    size: u32,
    op: &mut Op<D>,
) -> Option<(Handler<D>, Flow)> {
    let [first, second, third] = kinds;
    let mnemonic = instruction.mnemonic();
    let source = if matches!(mnemonic, M::Andn | M::Mulx | M::Pdep | M::Pext) {
        std::mem::swap(&mut op.second, &mut op.extra);
        third
    } else {
        second
    };
    let run: Handler<D> = match mnemonic {
        M::Tzcnt => by_source!(source, size, count_zeros, false),
        M::Lzcnt => by_source!(source, size, count_zeros, true),
        M::Andn => by_source!(source, size, and_not),
        M::Bextr => by_source!(source, size, bit_extract),
        M::Blsi => by_source!(source, size, lowest_bit, 0),
        M::Blsmsk => by_source!(source, size, lowest_bit, 1),
        M::Blsr => by_source!(source, size, lowest_bit, 2),
        M::Bzhi => by_source!(source, size, zero_high),
        M::Mulx => by_source!(source, size, multiply_pair),
        M::Pdep => by_source!(source, size, gather_bits, false),
        M::Pext => by_source!(source, size, gather_bits, true),
        M::Rorx => by_source!(source, size, rotate_right),
        M::Sarx => by_source!(source, size, shift_plain, 0),
        M::Shlx => by_source!(source, size, shift_plain, 1),
        M::Shrx => by_source!(source, size, shift_plain, 2),
        M::Adcx => by_source!(source, size, add_chain, false),
        M::Adox => by_source!(source, size, add_chain, true),
        M::Movbe => match first {
            Kind::Register => by_width!(size, move_swapped, InRegister, FromMemory),
            Kind::Memory => by_width!(size, move_swapped, InMemory, FromRegister),
            _ => return None,
        },
        M::Cmpxchg8b => compare_exchange_pair::<D, W32>,
        M::Cmpxchg16b => compare_exchange_pair::<D, W64>,
        M::Rdfsbase => by_width!(size, read_base, SEGMENT_FS),
        M::Rdgsbase => by_width!(size, read_base, SEGMENT_GS),
        M::Wrfsbase => by_width!(size, write_base, SEGMENT_FS),
        M::Wrgsbase => by_width!(size, write_base, SEGMENT_GS),
        M::Rdrand | M::Rdseed => by_width!(size, random),
        _ => return None,
    };
    Some((run, Flow::Next))
}
