//! The three results against their bound, for a long and a short sum.
#![forbid(unsafe_code)]

use ch03::{groups, lanes, plain};
use tensor::testing::Reference;

fn main() {
    // ANCHOR: main
    for terms in [1003, 7] {
        let x: Vec<f32> = (1..=terms).map(|n| 1.0 / n as f32).collect();
        let mut exact = Reference::default();
        x.iter().for_each(|&x| exact.add(x, x));
        println!("{terms} terms, bound {:.1e}", exact.bound());
        for (name, result) in [
            ("plain", plain(&x, &x)),
            ("lanes", lanes(&x, &x)),
            ("groups", groups(&x, &x)),
        ] {
            let error = (f64::from(result) - exact.sum).abs();
            let verdict = match exact.accepts(result) {
                Some(_) => "accepted",
                None => "refused",
            };
            println!("  {name:<6} error {error:.1e}  {verdict}");
        }
    }
    // ANCHOR_END: main
}
