//! Read the old keys while a new one is written.
use tensor::{Tensor, TensorError};

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    let mut keys: Tensor<f32> = Tensor::zeros(&[256, 288])?;
    let past = keys.view().slice(0, 0..7)?;
    let mut now = keys.view_mut().slice(0, 7..8)?;
    now.row_mut(&[0])?.copy_from_slice(past.row(&[6])?);
    Ok(())
}
// ANCHOR_END: main
