//! A scale cannot be changed without its numbers.
use tensor::{QuantRow, TensorError};

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    let row = QuantRow::new(&[127, -64, 3], 0.01)?;
    let louder = QuantRow { scale: 0.02, ..row };
    println!("{louder:?}");
    Ok(())
}
// ANCHOR_END: main
