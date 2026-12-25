//! What this processor can do, and the way to the code that needs it.
#![allow(unsafe_code)]

use crate::{TensorError, ViewMut, kernels, packed};

#[non_exhaustive]
// ANCHOR: cpu
/// The instructions that a kernel may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// What every processor of this architecture has.
    Plain,
    /// x86-64 with AVX2 and FMA.
    Avx2,
    /// Arm64 with NEON.
    Neon,
}

/// Proof that this processor has the instructions of a level. The field
/// is private, so `detect` and `plain` are the only ways to get one.
#[derive(Clone, Copy, Debug)]
pub struct Cpu {
    level: Level,
}
// ANCHOR_END: cpu

impl Cpu {
    // ANCHOR: detect
    /// Ask the processor for the best level.
    pub fn detect() -> Cpu {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            return Cpu { level: Level::Avx2 };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Cpu { level: Level::Neon };
        }
        Cpu::plain()
    }
    // ANCHOR_END: detect

    /// Use no special instructions, even if there are some.
    pub fn plain() -> Cpu {
        Cpu { level: Level::Plain }
    }

    /// The level that was found or chosen.
    pub fn level(self) -> Level {
        self.level
    }

    // ANCHOR: dot
    /// The sum of all `x[i] * y[i]`.
    pub fn dot(self, x: &[f32], y: &[f32]) -> Result<f32, TensorError> {
        let (expected, found) = (x.len(), y.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        Ok(match self.level {
            // SAFETY: a `Cpu` with this level comes from `detect`,
            // which has found AVX2 and FMA.
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { dot_avx2(x, y) },
            #[cfg(target_arch = "aarch64")]
            Level::Neon => kernels::dot::<4, 8>(x, y),
            _ => kernels::dot_plain(x, y),
        })
    }
    // ANCHOR_END: dot

    // ANCHOR: run
    /// Call `f` where the compiler may use the instructions of this
    /// level. They reach everything that is inlined into `f`.
    pub fn run<R>(self, f: impl FnOnce() -> R) -> R {
        match self.level {
            // SAFETY: as in `dot`, this level is the proof.
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { run_avx2(f) },
            _ => f(),
        }
    }
    // ANCHOR_END: run

    // ANCHOR: add_block
    /// Rows and columns of the tile that the kernel calculates
    pub(crate) fn tile(self) -> [usize; 2] {
        match self.level {
            Level::Plain => [packed::MR, packed::NR],
            Level::Avx2 => AVX2,
            Level::Neon => NEON,
        }
    }

    /// c += a * b for one block. Both are packed for `self.tile()`.
    pub(crate) fn add_block(
        self,
        depth: usize,
        a: &[f32],
        b: &[f32],
        c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        match self.level {
            // SAFETY: as in `dot`, this level is the proof.
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { add_block_avx2(depth, a, b, c) },
            // SAFETY: the same for NEON.
            #[cfg(target_arch = "aarch64")]
            Level::Neon => unsafe { add_block_neon(depth, a, b, c) },
            _ => packed::add_block(packed::kernel, depth, a, b, c),
        }
    }
    // ANCHOR_END: add_block
}

// ANCHOR: run_avx2
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn run_avx2<R>(f: impl FnOnce() -> R) -> R {
    f()
}
// ANCHOR_END: run_avx2

/// Tiles that fill the registers: 16 with 8 floats, or 32 with 4
const AVX2: [usize; 2] = [6, 16];
const NEON: [usize; 2] = [8, 12];

// ANCHOR: add_block_avx2
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn add_block_avx2(
    depth: usize,
    a: &[f32],
    b: &[f32],
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let kernel = kernels::tile::<{ AVX2[0] }, { AVX2[1] }>;
    packed::add_block(kernel, depth, a, b, c)
}
// ANCHOR_END: add_block_avx2

// ANCHOR: add_block_neon
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn add_block_neon(
    depth: usize,
    a: &[f32],
    b: &[f32],
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    // The type compares the size of this tile with `NEON`.
    let kernel = |a: &[f32], b: &[f32]| -> [[f32; NEON[1]]; NEON[0]] {
        crate::neon::tile(a, b)
    };
    packed::add_block(kernel, depth, a, b, c)
}
// ANCHOR_END: add_block_neon

// ANCHOR: dot_avx2
/// The same source, compiled for registers of 8 floats
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_avx2(x: &[f32], y: &[f32]) -> f32 {
    kernels::dot::<8, 8>(x, y)
}
// ANCHOR_END: dot_avx2

impl Default for Cpu {
    fn default() -> Cpu {
        Cpu::detect()
    }
}
