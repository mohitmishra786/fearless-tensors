//! Appendix B. AVX-512 with the stable compiler. The parts for the
//! nightly compiler are in the folder `nightly`.
#![allow(unsafe_code)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use tensor::kernels;

mod tiles;
pub use tiles::Tile;

// ANCHOR: proof
/// Proof that this processor has AVX-512
#[derive(Clone, Copy, Debug)]
pub struct Avx512(());

impl Avx512 {
    /// Ask the processor.
    pub fn detect() -> Option<Avx512> {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            return Some(Avx512(()));
        }
        None
    }

    /// Call `f` where the compiler may use 32 registers of 512 bits.
    pub fn run<R>(self, f: impl FnOnce() -> R) -> R {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: only `detect` makes this type, and it has asked.
        return unsafe { run(f) };
        #[cfg(not(target_arch = "x86_64"))]
        f()
    }
    // ANCHOR_END: proof

    // ANCHOR: kernels
    /// The sum of all `x[i] * y[i]`
    pub fn dot(self, x: &[f32], y: &[f32]) -> f32 {
        self.run(
            #[inline(always)]
            || kernels::dot::<16, 8>(x, y),
        )
    }

    /// The product of a panel with `R` rows and one with 32 columns
    pub fn tile<const R: usize>(
        self,
        a: &[f32],
        b: &[f32],
    ) -> [[f32; 32]; R] {
        self.run(
            #[inline(always)]
            || kernels::tile::<R, 32>(a, b),
        )
    }
    // ANCHOR_END: kernels

    /// The same with an array for each register
    pub fn registers<const R: usize>(
        self,
        a: &[f32],
        b: &[f32],
    ) -> Tile<R> {
        self.run(
            #[inline(always)]
            || tiles::registers(a, b),
        )
    }

    /// The same with intrinsics
    pub fn intrinsics<const R: usize>(
        self,
        a: &[f32],
        b: &[f32],
    ) -> Tile<R> {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as in `run`.
        return unsafe { tiles::intrinsics(a, b) };
        #[cfg(not(target_arch = "x86_64"))]
        tiles::registers(a, b)
    }

    /// The same as `dot`, with a mask for the rest
    pub fn dot_mask(self, x: &[f32], y: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as in `run`.
        return unsafe { dot_mask(x, y) };
        #[cfg(not(target_arch = "x86_64"))]
        kernels::dot_plain(x, y)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn run<R>(f: impl FnOnce() -> R) -> R {
    f()
}

// ANCHOR: mask
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn dot_mask(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    let mut sum = _mm512_setzero_ps();
    for (x, y) in x[..n].chunks(16).zip(y[..n].chunks(16)) {
        let mask = u16::MAX >> (16 - x.len()); // a 1 for each float
        // SAFETY: a place without a 1 in the mask is not read, and
        // both slices have a float for each 1.
        let (x, y) = unsafe {
            (
                _mm512_maskz_loadu_ps(mask, x.as_ptr()),
                _mm512_maskz_loadu_ps(mask, y.as_ptr()),
            )
        };
        sum = _mm512_fmadd_ps(x, y, sum);
    }
    _mm512_reduce_add_ps(sum)
}
// ANCHOR_END: mask

/// The tile with 6 x 16 floats of chapter 9, for AVX2 and NEON
pub fn tile_before(
    cpu: tensor::Cpu,
    a: &[f32],
    b: &[f32],
) -> [[f32; 16]; 6] {
    cpu.run(
        #[inline(always)]
        || kernels::tile::<6, 16>(a, b),
    )
}

/// `n` floats that start `offset` floats after a border of 64 bytes
pub fn place(buffer: &[f32], n: usize, offset: usize) -> &[f32] {
    let border = buffer.as_ptr().align_offset(64);
    &buffer[border + offset..][..n]
}
