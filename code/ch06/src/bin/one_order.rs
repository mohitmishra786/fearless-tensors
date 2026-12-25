//! One product, for tools that count: one_order NAME N
#![forbid(unsafe_code)]

use ch06::ORDERS;
use std::hint::black_box;

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().expect("an order, or none");
    let n = args.next().and_then(|n| n.parse().ok()).expect("n");
    let (a, b) = (vec![0.5; n * n], vec![0.25; n * n]);
    let mut c = vec![0.0; n * n];
    // With the name "none", a tool counts what the preparation costs.
    if let Some((_, f)) = ORDERS.iter().find(|(o, _)| *o == name) {
        f(n, &a, &b, &mut c);
    }
    black_box((a, b, c));
}
