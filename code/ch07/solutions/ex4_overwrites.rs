//! Exercise 4. This product passes every test with small matrices.
//!
//! It cuts the sum over p into blocks of `depth` steps. The result should
//! be a * b, whatever `c` contained before.
//!
//! Each block has a part of the sum. The starter writes the part of the
//! second block over the one of the first. With n up to 64 there is only
//! one block, and everything is right.
//!
//! Adding alone is not enough: then the old content of `c` stays in the
//! sum. So `c` is set to zero once, in front of all blocks. Another good
//! answer writes in the first block and adds in the others.

/// c = a * b for n x n matrices
pub fn product(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let depth = 64;
    c[..n * n].fill(0.0);
    for p0 in (0..n).step_by(depth) {
        for i in 0..n {
            for j in 0..n {
                let ps = p0..n.min(p0 + depth);
                let sum: f32 =
                    ps.map(|p| a[i * n + p] * b[p * n + j]).sum();
                c[i * n + j] += sum;
            }
        }
    }
}
