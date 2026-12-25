//! A bug that small tests cannot see.
#![forbid(unsafe_code)]

use tensor::testing::Rng;

// ANCHOR: product
/// c = a * b for n x n matrices, in blocks of 256 columns of `a`
fn product(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for p0 in (0..n).step_by(256) {
        for i in 0..n {
            for j in 0..n {
                let ps = p0..n.min(p0 + 256);
                let sum = ps.map(|p| a[i * n + p] * b[p * n + j]).sum();
                c[i * n + j] = sum;
            }
        }
    }
}
// ANCHOR_END: product

fn main() {
    let mut rng = Rng::new(4);
    println!("  n   c[0]     should be");
    for n in [24, 256, 257] {
        let mut random =
            || (0..n * n).map(|_| rng.unit()).collect::<Vec<f32>>();
        let (a, b, mut c) = (random(), random(), random());
        product(n, &a, &b, &mut c);
        let first: f32 = (0..n).map(|p| a[p] * b[p * n]).sum();
        println!("{n:3}   {:7.4}  {first:7.4}", c[0]);
    }
}
