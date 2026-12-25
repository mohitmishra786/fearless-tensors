//! One gradient, by hand and with a tape, for several numbers of points
#![forbid(unsafe_code)]

use app_c::{gradient, points, start, tape};
use bench::{Summary, time};
use tensor::TensorError;
use tensor::testing::Rng;

fn main() -> Result<(), TensorError> {
    println!("way,points,hidden,{}", Summary::COLUMNS);
    let mut rng = Rng::new(3);
    for (count, hidden) in [(1, 16), (256, 16), (256, 256)] {
        let (x, want) = points(count, &mut rng)?;
        let weights = start(hidden, &mut rng)?;
        let hand = time(|| gradient(&weights, &x, &want));
        println!("hand,{count},{hidden},{hand}");
        let tape = time(|| tape::gradient(&weights, &x, &want));
        println!("tape,{count},{hidden},{tape}");
    }
    Ok(())
}
