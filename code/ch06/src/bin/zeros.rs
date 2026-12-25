//! A shortcut for zeros that changes the result.
#![forbid(unsafe_code)]

// ANCHOR: skip
/// c += a * b for n x n matrices, without the rows that count nothing
fn product(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for (a, c) in a.chunks_exact(n).zip(c.chunks_exact_mut(n)) {
        for (factor, b) in a.iter().zip(b.chunks_exact(n)) {
            if *factor == 0.0 {
                continue; // zero times anything is zero
            }
            for (c, b) in c.iter_mut().zip(b) {
                *c += factor * b;
            }
        }
    }
}
// ANCHOR_END: skip

fn main() {
    let a = [0.0, 1.0, 1.0, 1.0];
    let b = [f32::INFINITY, 2.0, 3.0, 4.0];
    let mut c = [0.0; 4];
    product(2, &a, &b, &mut c);
    println!("with the shortcut   {c:?}");
    let mut c = [0.0; 4];
    ch06::ijp(2, &a, &b, &mut c);
    println!("by the definition   {c:?}");
}
