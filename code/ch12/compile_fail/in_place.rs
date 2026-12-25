//! The result cannot go to a matrix that is still read.
use tensor::{Tensor, TensorError, zip_with};

// ANCHOR: main
fn double(x: &mut Tensor<f32>) -> Result<(), TensorError> {
    let to = x.view_mut();
    zip_with(x.view(), x.view(), to, |a, b| a + b)
}
// ANCHOR_END: main

fn main() {
    double(&mut Tensor::zeros(&[2, 2]).unwrap()).unwrap();
}
