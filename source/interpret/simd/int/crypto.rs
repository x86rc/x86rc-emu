use crate::interpret::simd::{from_u32x4, to_u32x4};

const fn multiply(mut a: u8, mut b: u8) -> u8 {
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

const SBOX: [u8; 256] = {
    let mut table = [0x63; 256];
    let (mut p, mut q) = (1u8, 1u8);
    loop {
        p ^= (p << 1) ^ if p & 0x80 != 0 { 0x1B } else { 0 };
        q ^= q << 1;
        q ^= q << 2;
        q ^= q << 4;
        if q & 0x80 != 0 {
            q ^= 0x09;
        }
        table[p as usize] =
            0x63 ^ q ^ q.rotate_left(1) ^ q.rotate_left(2) ^ q.rotate_left(3) ^ q.rotate_left(4);
        if p == 1 {
            break table;
        }
    }
};

const INVERSE: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[SBOX[i] as usize] = i as u8;
        i += 1;
    }
    table
};

const MIX: [u8; 4] = [2, 3, 1, 1];
const INVERSE_MIX: [u8; 4] = [14, 11, 13, 9];

fn substitute(state: u128, table: &[u8; 256]) -> u128 {
    u128::from_le_bytes(state.to_le_bytes().map(|byte| table[byte as usize]))
}

fn shift_rows(state: u128, step: usize) -> u128 {
    let bytes = state.to_le_bytes();
    u128::from_le_bytes(std::array::from_fn(|i| {
        bytes[(i + 4 * step * (i % 4)) % 16]
    }))
}

fn mix_columns(state: u128, matrix: [u8; 4]) -> u128 {
    let bytes = state.to_le_bytes();
    u128::from_le_bytes(std::array::from_fn(|i| {
        let (column, row) = (i / 4 * 4, i % 4);
        (0..4).fold(0, |sum, k| {
            sum ^ multiply(matrix[(k + 4 - row) % 4], bytes[column + k])
        })
    }))
}

pub(super) fn encrypt(state: u128, last: bool) -> u128 {
    let state = substitute(shift_rows(state, 1), &SBOX);
    if last {
        state
    } else {
        mix_columns(state, MIX)
    }
}

pub(super) fn decrypt(state: u128, last: bool) -> u128 {
    let state = substitute(shift_rows(state, 3), &INVERSE);
    if last {
        state
    } else {
        mix_columns(state, INVERSE_MIX)
    }
}

pub(super) fn inverse_mix(state: u128) -> u128 {
    mix_columns(state, INVERSE_MIX)
}

pub(super) fn key_assist(state: u128, round: u8) -> u128 {
    let [_, x1, _, x3] = to_u32x4(substitute(state, &SBOX));
    let round = u32::from(round);
    from_u32x4([
        x1,
        x1.rotate_right(8) ^ round,
        x3,
        x3.rotate_right(8) ^ round,
    ])
}

pub(super) fn carryless(a: u64, b: u64) -> u128 {
    (0..64)
        .filter(|i| (b >> i) & 1 != 0)
        .fold(0, |product, i| product ^ u128::from(a) << i)
}
