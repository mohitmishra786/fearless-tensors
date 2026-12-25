//! AMX: eight registers that are matrices of 16 rows with 64 bytes.

use std::arch::x86_64::*;
use std::ffi::c_long;

// ANCHOR: types
/// 16 rows of `a`, 64 columns
pub type Rows = [[u8; 64]; 16];
/// 64 rows of `b`, 16 columns. Four numbers below each other in `b`
/// are neighbours here.
pub type Groups = [[i8; 64]; 16];
/// 16 rows and 16 columns of the result
pub type Sums = [[i32; 16]; 16];
// ANCHOR_END: types

/// The layout that `_tile_loadconfig` reads
#[repr(C)]
struct Config {
    palette: u8,
    start_row: u8,
    reserved: [u8; 14],
    row_bytes: [u16; 16],
    rows: [u8; 16],
}

// ANCHOR: detect
unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
}

/// Proof that the processor has AMX and that Linux lets us use it
#[derive(Clone, Copy, Debug)]
pub struct Amx(());

impl Amx {
    /// Ask the processor, and then the system.
    pub fn detect() -> Option<Amx> {
        const ARCH_PRCTL: c_long = 158;
        const REQUEST_PERMISSION: c_long = 0x1023;
        const TILE_DATA: c_long = 18;
        if !is_x86_feature_detected!("amx-int8") {
            return None;
        }
        // SAFETY: this call takes two numbers and touches no memory.
        let failed = unsafe {
            syscall(ARCH_PRCTL, REQUEST_PERMISSION, TILE_DATA)
        };
        (failed == 0).then_some(Amx(()))
    }
    // ANCHOR_END: detect

    /// The product of 32 rows and 32 columns, in four parts
    pub fn product(
        self,
        a: [&[Rows]; 2],
        b: [&[Groups]; 2],
    ) -> [Sums; 4] {
        // SAFETY: only `detect` makes this type, and the processor and
        // the system have both agreed.
        unsafe { product(a, b) }
    }
}

// ANCHOR: product
#[target_feature(enable = "amx-tile,amx-int8")]
fn product(
    [a0, a1]: [&[Rows]; 2],
    [b0, b1]: [&[Groups]; 2],
) -> [Sums; 4] {
    let mut sums = [[[0; 16]; 16]; 4];
    let config = all_tiles();
    let steps = a0.iter().zip(a1).zip(b0.iter().zip(b1));
    // SAFETY: the configuration is valid. Each load and store has 16
    // rows with 64 bytes, and so has each array.
    unsafe {
        _tile_loadconfig((&raw const config).cast());
        for ((a0, a1), (b0, b1)) in steps {
            _tile_loadd::<4>(a0.as_ptr().cast(), 64);
            _tile_loadd::<5>(a1.as_ptr().cast(), 64);
            _tile_loadd::<6>(b0.as_ptr().cast(), 64);
            _tile_loadd::<7>(b1.as_ptr().cast(), 64);
            _tile_dpbusd::<0, 4, 6>(); // tile 0 += tile 4 * tile 6
            _tile_dpbusd::<1, 4, 7>();
            _tile_dpbusd::<2, 5, 6>();
            _tile_dpbusd::<3, 5, 7>();
        }
        _tile_stored::<0>(sums[0].as_mut_ptr().cast(), 64);
        _tile_stored::<1>(sums[1].as_mut_ptr().cast(), 64);
        _tile_stored::<2>(sums[2].as_mut_ptr().cast(), 64);
        _tile_stored::<3>(sums[3].as_mut_ptr().cast(), 64);
        _tile_release();
    }
    sums
}
// ANCHOR_END: product

/// Eight tiles with 16 rows of 64 bytes. Loading it sets them to zero.
fn all_tiles() -> Config {
    let used = |tile: usize| tile < 8;
    Config {
        palette: 1,
        start_row: 0,
        reserved: [0; 14],
        row_bytes: std::array::from_fn(|t| u16::from(used(t)) * 64),
        rows: std::array::from_fn(|t| u8::from(used(t)) * 16),
    }
}

/// The same with four loops
pub fn plain(a: [&[Rows]; 2], b: [&[Groups]; 2]) -> [Sums; 4] {
    let mut all = [[[0_i32; 16]; 16]; 4];
    for (part, sums) in all.iter_mut().enumerate() {
        for (a, b) in a[part / 2].iter().zip(b[part % 2]) {
            for (a, sums) in a.iter().zip(sums.iter_mut()) {
                for (j, sum) in sums.iter_mut().enumerate() {
                    for (p, &a) in a.iter().enumerate() {
                        let b = b[p / 4][4 * j + p % 4];
                        *sum += i32::from(a) * i32::from(b);
                    }
                }
            }
        }
    }
    all
}
