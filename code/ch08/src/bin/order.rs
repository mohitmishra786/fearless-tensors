//! One sum, four orders of the additions.
#![forbid(unsafe_code)]

use ch08::{kahan, sum_lanes, sum_loop};
use tensor::testing::Rng;

fn main() {
    let mut rng = Rng::new(6);
    let x: Vec<f32> = (0..100_000).map(|_| rng.unit()).collect();
    let exact: f64 = x.iter().map(|x| f64::from(*x)).sum();
    println!("in f64          {exact:.6}");
    println!("one sum         {:.6}", sum_loop(&x));
    println!("eight sums      {:.6}", sum_lanes(&x));
    println!("with the losses {:.6}", kahan(&x));
}
