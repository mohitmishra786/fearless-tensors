//! The same numbers in two formats with 16 bits.
#![forbid(unsafe_code)]

use tensor::half::{from_bf16, from_f16, to_bf16, to_f16};

// ANCHOR: main
fn main() {
    println!("           x          f16           bf16");
    for x in [1.0 / 3.0, 1000.1, 65519.0, 65520.0, 1e-6, 1e-9] {
        let (f16, bf16) = (from_f16(to_f16(x)), from_bf16(to_bf16(x)));
        println!("{x:>12?} {f16:>12?} {bf16:>14?}");
    }
}
// ANCHOR_END: main
