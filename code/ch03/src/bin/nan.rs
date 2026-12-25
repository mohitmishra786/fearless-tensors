//! A check with a tolerance, and a result that is not a number.
#![forbid(unsafe_code)]

use ch03::plain;
use tensor::testing::Reference;

fn main() {
    // ANCHOR: main
    let (x, y) = ([1e30, 1e30], [1e30, -1e30]);
    let result = plain(&x, &y);
    let expected = 0.0;
    if (result - expected).abs() > 1e-5 {
        println!("tolerance: refused");
    } else {
        println!("tolerance: accepted {result}");
    }

    let mut exact = Reference::default();
    exact.add(x[0], y[0]);
    exact.add(x[1], y[1]);
    println!("bound:     {:?}", exact.accepts(result));
    // ANCHOR_END: main
}
