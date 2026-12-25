//! The distance from a float to the next one.
#![forbid(unsafe_code)]

fn main() {
    // ANCHOR: gaps
    for x in [1.0_f32, 1.9, 2.0, 1000.0, 16_777_216.0] {
        println!("{x:>10}  next one is {:e} away", x.next_up() - x);
    }
    // ANCHOR_END: gaps
    println!("16777216 + 1 = {}", 16_777_216.0_f32 + 1.0);
}
