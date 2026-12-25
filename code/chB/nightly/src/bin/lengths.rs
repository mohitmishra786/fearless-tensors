//! One program on processors with different vectors
#![forbid(unsafe_code)]

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn main() {
    // ANCHOR: main
    if let Some(sve) = nightly::sve::Sve::detect() {
        let x: Vec<f32> = (1..=1000).map(|n| 1.0 / n as f32).collect();
        let bits = 32 * sve.lanes();
        println!("{bits:4} bits: {:.7}", sve.dot(&x, &x));
    }
    // ANCHOR_END: main
}

#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
fn main() {}
