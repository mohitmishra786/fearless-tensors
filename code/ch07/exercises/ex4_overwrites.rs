//! Exercise 4. This product passes every test with small matrices.
//!
//! It cuts the sum over p into blocks of `depth` steps. The result should
//! be a * b, whatever `c` contained before.
//!
//! Fails with: only the last block is left

/// c = a * b for n x n matrices
pub fn product(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let depth = 64;
    for p0 in (0..n).step_by(depth) {
        for i in 0..n {
            for j in 0..n {
                let ps = p0..n.min(p0 + depth);
                let sum: f32 =
                    ps.map(|p| a[i * n + p] * b[p * n + j]).sum();
                c[i * n + j] = sum;
            }
        }
    }
}
