//! Kernels in safe Rust. They become fast when a caller compiles them
//! for the registers of its processor, as [`Cpu`](crate::Cpu) does.
#![forbid(unsafe_code)]

// ANCHOR: dot_plain
/// The sum of all `x[i] * y[i]`, in 8 separate sums. If one slice is
/// longer, the rest of it is not used.
pub fn dot_plain(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    let (x, x_rest) = x[..n].as_chunks::<8>();
    let (y, y_rest) = y[..n].as_chunks::<8>();
    let mut sums = [0.0; 8];
    for (x, y) in x.iter().zip(y) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    let rest = x_rest.iter().zip(y_rest).map(|(x, y)| x * y);
    sums.into_iter().chain(rest).sum()
}
// ANCHOR_END: dot_plain

// ANCHOR: dot
/// The sum of all `x[i] * y[i]`, in `N` arrays of `L` sums. Each step
/// is a fused multiply-add, so the processor should have one.
#[inline(always)]
pub fn dot<const L: usize, const N: usize>(
    x: &[f32],
    y: &[f32],
) -> f32 {
    const { assert!(L > 0 && N > 0) }
    let n = x.len().min(y.len());
    let (x, x_rest) = x[..n].as_chunks::<L>();
    let (y, y_rest) = y[..n].as_chunks::<L>();
    let mut sums = [[0.0; L]; N];

    let (x, x_few) = x.as_chunks::<N>();
    let (y, y_few) = y.as_chunks::<N>();
    for (x, y) in x.iter().zip(y) {
        for i in 0..N {
            sums[i] = add_product(&x[i], &y[i], sums[i]);
        }
    }
    // ANCHOR_END: dot

    // ANCHOR: rest
    let mut lanes = sums[0];
    for s in &sums[1..] {
        for l in 0..L {
            lanes[l] += s[l];
        }
    }
    for (x, y) in x_few.iter().zip(y_few) {
        lanes = add_product(x, y, lanes);
    }
    let mut sum = lanes.iter().sum();
    for (x, y) in x_rest.iter().zip(y_rest) {
        sum = x.mul_add(*y, sum);
    }
    sum
}
// ANCHOR_END: rest

// ANCHOR: tile
/// The product of a panel of `a` with `MR` rows and a panel of `b` with
/// `NR` columns, for processors with a fused multiply-add
#[inline(always)]
pub fn tile<const MR: usize, const NR: usize>(
    a: &[f32],
    b: &[f32],
) -> [[f32; NR]; MR] {
    let mut tile = [[0.0_f32; NR]; MR];
    let (a, _) = a.as_chunks::<MR>();
    let (b, _) = b.as_chunks::<NR>();
    for (a, b) in a.iter().zip(b) {
        for i in 0..MR {
            for j in 0..NR {
                tile[i][j] = a[i].mul_add(b[j], tile[i][j]);
            }
        }
    }
    tile
}
// ANCHOR_END: tile

// ANCHOR: add_product
/// `x * y + sum` in each lane, with one rounding
#[inline(always)]
fn add_product<const L: usize>(
    x: &[f32; L],
    y: &[f32; L],
    sum: [f32; L],
) -> [f32; L] {
    std::array::from_fn(|l| x[l].mul_add(y[l], sum[l]))
}
// ANCHOR_END: add_product
