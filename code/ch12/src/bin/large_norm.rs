//! A mean square that does not fit.
use tensor::{Cpu, TensorError};

fn main() -> Result<(), TensorError> {
    // ANCHOR: main
    for size in [1.0, 1e10, 1e20] {
        let mut x = [3.0 * size, 4.0 * size];
        Cpu::detect().rms_norm(&mut x, &[1.0, 1.0])?;
        println!("{size:e} {x:?}");
    }
    // ANCHOR_END: main
    Ok(())
}
