//! Three results that differ in the seventh digit.
#![forbid(unsafe_code)]

use ch03::{groups, lanes, plain};

fn main() {
    // ANCHOR: main
    let x: Vec<f32> = (1..=1003).map(|n| 1.0 / n as f32).collect();
    println!("plain  {:.8}", plain(&x, &x));
    println!("lanes  {:.8}", lanes(&x, &x));
    println!("groups {:.8}", groups(&x, &x));
    // ANCHOR_END: main
}
