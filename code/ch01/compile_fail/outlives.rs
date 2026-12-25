//! A view that outlives the tensor it reads.

use tensor::{Tensor, TensorError, View};

// ANCHOR: outlives
fn first_rows() -> Result<View<'static, f32>, TensorError> {
    let table = Tensor::<f32>::zeros(&[3, 4])?;
    table.view().slice(0, 0..2)
}
// ANCHOR_END: outlives

fn main() {
    println!("{}", first_rows().unwrap());
}
