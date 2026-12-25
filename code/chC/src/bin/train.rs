//! Learn a circle from 256 points.
#![forbid(unsafe_code)]

use app_c::{picture, points, start, tape};
use tensor::testing::Rng;
use tensor::{TensorError, update};

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    let mut rng = Rng::new(3);
    let (x, want) = points(256, &mut rng)?;
    let mut weights = start(16, &mut rng)?;
    println!("{}", picture(&weights)?);
    for step in 0..=5000 {
        let (loss, d) = tape::gradient(&weights, &x, &want)?;
        if step % 1000 == 0 {
            println!("step {step:4}, loss {loss:.3}");
        }
        for (w, d) in weights.iter_mut().zip(&d) {
            update(w.view_mut(), d.view(), |w, d| w - 0.2 * d)?;
        }
    }
    println!("\n{}", picture(&weights)?);
    Ok(())
}
// ANCHOR_END: main
