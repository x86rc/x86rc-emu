const BASIC_LIMIT: u32 = 0xD;
const HYPERVISOR_FIRST: u32 = 0x4000_0000;
const HYPERVISOR_LAST: u32 = 0x4000_0001;
const EXTENDED_FIRST: u32 = 0x8000_0000;
const EXTENDED_LIMIT: u32 = 0x8000_0008;
const OSXSAVE_FEATURE: u32 = 1 << 27;

const BASIC: [[u32; 4]; 4] = [
    [0xD, 0x756E_6547, 0x6C65_746E, 0x4965_6E69],
    [0x306C4, 0x800, 0xF6D8_3203, 0x078B_FBFD],
    [0x1, 0, 0, 0x2C_307D],
    [0, 0, 0, 0],
];

const CACHE: [[u32; 4]; 3] = [
    [0x121, 0x01C0_003F, 0x3F, 0x1],
    [0x122, 0x01C0_003F, 0x3F, 0x1],
    [0x143, 0x03C0_003F, 0xFFF, 0x1],
];

const STATE_0: [u32; 4] = [0xE7, 0x240, 0xA80, 0];

const EXTENDED: [[u32; 4]; 9] = [
    [0x8000_0008, 0x756E_6547, 0x6C65_746E, 0x4965_6E69],
    [0x306C4, 0, 0x21, 0x2810_0800],
    [0x6574_6E49, 0x6F43_206C, 0x5020_6572, 0x6563_6F72],
    [0x726F_7373, 0x6148_2820, 0x6C65_7773, 0x296C],
    [0, 0, 0, 0],
    [0x01FF_01FF, 0x01FF_01FF, 0x4002_0140, 0x4002_0140],
    [0, 0x4200_4200, 0x0200_8140, 0],
    [0, 0, 0, 0],
    [0x3028, 0, 0, 0],
];

fn indexed(table: &[[u32; 4]], subleaf: u32) -> [u32; 4] {
    table.get(subleaf as usize).copied().unwrap_or([0; 4])
}

fn xsave_size(xcr0: u64) -> u32 {
    if xcr0 & 0x80 != 0 {
        0xA80
    } else if xcr0 & 0x40 != 0 {
        0x680
    } else if xcr0 & 0x20 != 0 {
        0x480
    } else if xcr0 & 0x04 != 0 {
        0x340
    } else {
        0x240
    }
}

fn xsavec_size(xcr0: u64) -> u32 {
    let mut size = 0x240;
    if xcr0 & 0x04 != 0 {
        size += 0x100;
    }
    if xcr0 & 0x20 != 0 {
        size += 0x40;
    }
    if xcr0 & 0x40 != 0 {
        size += 0x200;
    }
    if xcr0 & 0x80 != 0 {
        size += 0x400;
    }
    size
}

pub(crate) fn query(leaf: u32, subleaf: u32, osxsave: bool, xcr0: u64) -> [u32; 4] {
    let in_range = leaf <= BASIC_LIMIT
        || (HYPERVISOR_FIRST..=HYPERVISOR_LAST).contains(&leaf)
        || (EXTENDED_FIRST..=EXTENDED_LIMIT).contains(&leaf);
    let leaf = if in_range { leaf } else { BASIC_LIMIT };
    match leaf {
        1 => {
            let mut values = BASIC[1];
            if osxsave {
                values[2] |= OSXSAVE_FEATURE;
            }
            values
        }
        0..=3 => BASIC[leaf as usize],
        4 => indexed(&CACHE, subleaf),
        5 => [0, 0, 0x3, 0],
        6 => [0x4, 0, 0, 0],
        7 if subleaf == 0 => [1, 0xD1AF_03A9, 0x0000_5F42, 0],
        7 if subleaf == 1 => [0x20, 0, 0, 0],
        BASIC_LIMIT => match subleaf {
            0 => [STATE_0[0], xsave_size(xcr0), STATE_0[2], 0],
            1 => [0x3, xsavec_size(xcr0), 0, 0],
            2 => [0x100, 0x240, 0, 0],
            5 => [0x40, 0x440, 0, 0],
            6 => [0x200, 0x480, 0, 0],
            7 => [0x400, 0x680, 0, 0],
            _ => [0; 4],
        },
        EXTENDED_FIRST..=EXTENDED_LIMIT => EXTENDED[(leaf - EXTENDED_FIRST) as usize],
        _ => [0; 4],
    }
}
