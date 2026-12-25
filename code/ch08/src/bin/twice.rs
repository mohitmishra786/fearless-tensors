//! The same sum of the same numbers, four times.
#![forbid(unsafe_code)]

// ANCHOR: main
fn main() {
    let x = [0.1; 10];
    for _ in 0..4 {
        println!("{}", ch08::sum_algebraic(&x));
    }
}
// ANCHOR_END: main
