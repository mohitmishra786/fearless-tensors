//! Where buffers start, relative to a cache line.
#![forbid(unsafe_code)]

use tensor::{ALIGNMENT, Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    // ANCHOR: check
    let mut on_a_line = 0;
    for rows in 1..=100 {
        let t = Tensor::<f32>::zeros(&[rows, 3])?;
        if t.as_slice().as_ptr().addr().is_multiple_of(ALIGNMENT) {
            on_a_line += 1;
        }
    }
    println!("{on_a_line} of 100 tensors start on a line");
    // ANCHOR_END: check
    Ok(())
}
