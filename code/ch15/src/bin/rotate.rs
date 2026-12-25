//! After the rotation, a dot product depends on the distance of two
//! words and not on their places.
#![forbid(unsafe_code)]

use tensor::transformer::rotate;
use tensor::{Tensor, TensorError};

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    let (query, key) = ([1.0, 0.5, 0.8, 0.1], [0.9, 0.7, 0.2, 0.6]);
    let turned = |x: [f32; 4], place| -> Result<_, TensorError> {
        let mut x = Tensor::from_slice(&[1, 4], &x)?;
        rotate(x.view_mut(), 4, place)?;
        Ok(x)
    };
    println!("query at  key at  dot product");
    for (a, b) in [(0, 0), (3, 1), (103, 101), (3, 0), (1, 3)] {
        let (q, k) = (turned(query, a)?, turned(key, b)?);
        let pairs = q.as_slice().iter().zip(k.as_slice());
        let dot: f32 = pairs.map(|(q, k)| q * k).sum();
        println!("{a:8}  {b:6}  {dot:11.4}");
    }
    Ok(())
}
// ANCHOR_END: main
