//! A write while a view still reads the same numbers.

use tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    // ANCHOR: write
    let mut table = Tensor::<f32>::zeros(&[3, 4])?;
    let column = table.view().slice(1, 2..3)?;
    table.as_mut_slice()[2] = 7.0;
    println!("{column}");
    // ANCHOR_END: write
    Ok(())
}
