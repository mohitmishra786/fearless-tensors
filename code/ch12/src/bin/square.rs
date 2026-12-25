//! A mistake that a square matrix hides.
use tensor::{Tensor, TensorError, View, update};

// ANCHOR: main
/// Subtract the mean of each row.
fn center(mut x: Tensor<f32>) -> Result<Tensor<f32>, TensorError> {
    let (m, n) = (x.shape()[0], x.shape()[1]);
    let means = Tensor::from_fn(&[m], |i| {
        x.view().row(&[i]).unwrap().iter().sum::<f32>() / n as f32
    })?;
    let means: View<'_, f32> = means.view();
    update(x.view_mut(), means, |x, mean| x - mean)?;
    Ok(x)
}

fn main() -> Result<(), TensorError> {
    let x = |m, n| Tensor::from_fn(&[m, n], |i| (i / n) as f32);
    println!("2 x 2\n{}", center(x(2, 2)?)?.view());
    println!("2 x 3\n{}", center(x(2, 3)?).err().unwrap());
    Ok(())
}
// ANCHOR_END: main
