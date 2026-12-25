//! The gradient by hand against slopes from two points each.
#![forbid(unsafe_code)]

use app_c::{difference, gradient, numerical, points, start};
use tensor::TensorError;
use tensor::testing::Rng;

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    let mut rng = Rng::new(3);
    let (x, want) = points(64, &mut rng)?;
    let weights = start(16, &mut rng)?;
    let exact = gradient(&weights, &x, &want)?;
    println!("step    difference");
    for n in 0..8 {
        let step = 0.25_f32.powi(n + 1);
        let slopes = numerical(&weights, &x, &want, step)?;
        let error = difference(&slopes, &exact);
        println!("4^-{}    {error:.5}", n + 1);
    }
    Ok(())
}
// ANCHOR_END: main
