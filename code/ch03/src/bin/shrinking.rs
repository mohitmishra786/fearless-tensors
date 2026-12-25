//! A product with a bug, and the way to the smallest shape that shows it.
#![forbid(unsafe_code)]

use std::cell::Cell;
use tensor::testing::{Mismatch, Rng, check_matmul, shrink};
use tensor::{Tensor, TensorError, View, ViewMut};

// ANCHOR: blocks
/// c += a * b in blocks of 8 columns of `a`.
fn in_blocks(
    a: View<'_, f32>,
    b: View<'_, f32>,
    mut c: ViewMut<'_, f32>,
) {
    let &[k, n] = b.shape() else { return };
    for start in (0..k).step_by(8) {
        let len = (k - start).min(8);
        for i in 0..a.shape()[0] {
            for j in 0..n {
                for p in 0..len {
                    c[[i, j]] += a[[i, p]] * b[[start + p, j]];
                }
            }
        }
    }
}
// ANCHOR_END: blocks

/// Test the product on random numbers of one shape.
fn test(
    [m, k, n]: [usize; 3],
) -> Result<Result<f64, Mismatch>, TensorError> {
    let mut rng = Rng::new(7);
    let (a, b) = (rng.tensor(&[m, k])?, rng.tensor(&[k, n])?);
    let before = Tensor::zeros(&[m, n])?;
    let mut after = before.clone();
    in_blocks(a.view(), b.view(), after.view_mut());
    Ok(check_matmul(a.view(), b.view(), before.view(), after.view()))
}

fn main() -> Result<(), TensorError> {
    // ANCHOR: main
    let tries = Cell::new(0);
    let small = shrink([18, 21, 13], |shape| {
        let failed = test(shape).is_ok_and(|result| result.is_err());
        tries.set(tries.get() + 1);
        if failed {
            println!("try {:>2}: {shape:?} still fails", tries.get());
        }
        failed
    });
    println!("smallest: {small:?}, after {} tries", tries.get());
    if let Err(wrong) = test(small)? {
        println!("{wrong}");
    }
    // ANCHOR_END: main
    Ok(())
}
