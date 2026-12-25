//! An assertion that is right on paper and wrong in the computer.

use std::hint::black_box;

// ANCHOR: trace
/// The sum of the diagonal of an n x n matrix. Unsound!
fn trace(n: usize, a: &[f32]) -> f32 {
    assert!(n * n <= a.len());
    let mut sum = 0.0;
    for i in 0..n {
        // SAFETY: i < n, so i * n + i < n * n, and that was checked.
        sum += unsafe { a.get_unchecked(i * n + i) };
    }
    sum
}

fn main() {
    println!("{}", trace(2, &[1.0, 2.0, 3.0, 4.0]));
    let n = black_box(1 << 32);
    println!("{}", trace(n, &[1.0, 2.0, 3.0, 4.0]));
}
// ANCHOR_END: trace
