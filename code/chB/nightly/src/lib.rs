//! What only the nightly compiler can do: vectors for every processor,
//! AMX for x86-64, and SVE for Arm64.
#![feature(portable_simd)]
#![cfg_attr(target_arch = "x86_64", feature(x86_amx_intrinsics))]
#![cfg_attr(target_arch = "aarch64", feature(stdarch_aarch64_sve))]

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub mod amx;
pub mod portable;
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
pub mod sve;

/// The program says which features it must not miss: NEED="amx sve".
pub fn needed(feature: &str) -> bool {
    std::env::var("NEED").is_ok_and(|need| need.contains(feature))
}
