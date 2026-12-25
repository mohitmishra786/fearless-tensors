//! Memory that was promised and not written.
#![allow(unsafe_code)]

// ANCHOR: pack
/// Copy rows of `n` floats and make each one `width` floats long.
fn widen(x: &[f32], n: usize, width: usize) -> Vec<f32> {
    let len = x.len() / n * width;
    let mut to = Vec::with_capacity(len);
    let rows = x.chunks_exact(n);
    let spare = to.spare_capacity_mut().chunks_exact_mut(width);
    for (row, to) in rows.zip(spare) {
        for (x, to) in row.iter().zip(to) {
            to.write(*x);
        }
    }
    // SAFETY: the loop has written all rows.
    unsafe { to.set_len(len) };
    to
}
// ANCHOR_END: pack

fn main() {
    let packed = widen(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 4);
    let mut sum = 0.0;
    for x in &packed {
        sum += x;
    }
    println!("{sum}");
}
