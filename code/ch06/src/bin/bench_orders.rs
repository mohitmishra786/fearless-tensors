//! All six orders, for matrices from 32 x 32 to 1040 x 1040.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time, time_few};
use ch06::{ORDERS, Product, ijp_sum};
use std::hint::black_box;
use tensor::testing::Rng;

fn main() {
    let mut rng = Rng::new(8);
    println!("order,n,ghz,{}", Summary::COLUMNS);
    for n in [32, 64, 128, 256, 272, 512, 1024, 1040] {
        let mut random =
            || (0..n * n).map(|_| rng.unit()).collect::<Vec<f32>>();
        let (a, b, mut c) = (random(), random(), random());
        let more: [(&str, Product); 1] = [("ijp_sum", ijp_sum)];
        for (name, f) in ORDERS.into_iter().chain(more) {
            let mut run = || f(black_box(n), &a, &b, black_box(&mut c));
            let s =
                if n < 256 { time(run) } else { time_few(5, &mut run) };
            println!("{name},{n},{:.4},{s}", clock_ghz());
        }
    }
}
