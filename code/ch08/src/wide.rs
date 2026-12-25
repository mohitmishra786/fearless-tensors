//! Safe Rust, compiled for processors with wider registers, and the
//! kernels with intrinsics. Each function returns `None` if the processor
//! does not have the instructions.
#![allow(unsafe_code)]

use tensor::{Cpu, Level, kernels};

#[cfg(target_arch = "x86_64")]
use crate::avx2 as simd;
#[cfg(target_arch = "aarch64")]
use crate::neon as simd;

/// Floats in one register
pub const LANES: usize = simd::LANES;

/// Call `$f` compiled for AVX2 and FMA if this processor has them.
macro_rules! wide {
    ($name:ident $([$n:ident])?, $wide:ident, $f:expr) => {
        /// Safe Rust, compiled for AVX2 and FMA
        ///
        /// # Safety
        /// The processor has AVX2 and FMA.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        pub fn $wide$(<const $n: usize>)?(x: &[f32], y: &[f32]) -> f32 {
            $f(x, y)
        }

        /// The best that this processor has
        pub fn $name$(<const $n: usize>)?(
            cpu: Cpu,
            x: &[f32],
            y: &[f32],
        ) -> Option<f32> {
            match cpu.level() {
                Level::Plain => None,
                // SAFETY: a `Cpu` with this level is the proof that the
                // processor has AVX2 and FMA.
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => Some(unsafe { $wide$(::<$n>)?(x, y) }),
                _ => Some($f(x, y)),
            }
        }
    };
}

wide!(plain, plain_avx2, |x: &[f32], y: &[f32]| {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
});
wide!(mul_add, mul_add_avx2, |x: &[f32], y: &[f32]| {
    x.iter().zip(y).fold(0.0, |sum, (x, y)| x.mul_add(*y, sum))
});
wide!(algebraic, algebraic_avx2, crate::algebraic);
wide!(arrays[N], arrays_avx2, kernels::dot::<LANES, N>);

/// Call a kernel with intrinsics if the processor has them.
macro_rules! intrinsics {
    ($name:ident, $f:ident) => {
        /// The kernel with intrinsics and `N` registers for sums
        pub fn $name<const N: usize>(
            cpu: Cpu,
            x: &[f32],
            y: &[f32],
        ) -> Option<f32> {
            if cpu.level() == Level::Plain {
                return None;
            }
            // SAFETY: any other level is the proof that the processor
            // has the features of this architecture's kernels.
            Some(unsafe { simd::$f::<N>(x, y) })
        }
    };
}

intrinsics!(intrinsics, dot);
intrinsics!(filled, dot_filled);
