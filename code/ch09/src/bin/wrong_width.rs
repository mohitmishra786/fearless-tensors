//! A panel that was packed for another kernel.
#![forbid(unsafe_code)]

use tensor::kernels::tile;
use tensor::{Tensor, TensorError, pack};

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    // a has 4 rows with 2 columns, and b is a unit matrix.
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let a = Tensor::from_slice(&[4, 2], &a)?;
    let b = [1.0, 0.0, 0.0, 1.0];
    for width in [4, 3] {
        let mut panel = Vec::new();
        pack(a.view().transpose(0, 1)?, width, &mut panel)?;
        println!(
            "packed for {width} rows: {:?}",
            tile::<4, 2>(&panel, &b)
        );
    }
    Ok(())
}
// ANCHOR_END: main
