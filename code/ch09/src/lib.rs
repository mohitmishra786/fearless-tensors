//! Kernels for tiles of a matrix product, in several shapes and written
//! in several ways.
#![deny(unsafe_code)]

pub mod arrays;
pub mod cpus;
#[cfg(target_arch = "x86_64")]
#[path = "avx2.rs"]
pub mod intrinsics;
#[cfg(target_arch = "aarch64")]
#[path = "neon.rs"]
pub mod intrinsics;
pub mod written;
