//! Four numbers become small integers, and come back.
#![forbid(unsafe_code)]

use tensor::{Cpu, TensorError};

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    let x = [0.5, -1.27, 0.123, 0.004];
    let mut numbers = [0; 4];
    let scale = Cpu::detect().quantize(&x, &mut numbers)?;
    println!("scale {scale:.4}");
    println!("     x  integer    back    error");
    for (x, n) in x.into_iter().zip(numbers) {
        let back = f32::from(n) * scale;
        let error = back - x;
        println!("{x:6.3}  {n:7}  {back:6.3}  {error:7.4}");
    }
    Ok(())
}
// ANCHOR_END: main
