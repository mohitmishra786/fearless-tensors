//! Three ways to calculate a dot product. One of them is wrong.
#![forbid(unsafe_code)]

// ANCHOR: plain
/// One product after the other.
pub fn plain(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).fold(0.0, |sum, (x, y)| sum + x * y)
}
// ANCHOR_END: plain

// ANCHOR: lanes
/// Four sums side by side, added at the end.
pub fn lanes(x: &[f32], y: &[f32]) -> f32 {
    let mut sums = [0.0; 4];
    for (n, (x, y)) in x.iter().zip(y).enumerate() {
        sums[n % 4] += x * y;
    }
    sums.iter().sum()
}

/// The same, with a loop over groups of four.
pub fn groups(x: &[f32], y: &[f32]) -> f32 {
    let mut sums = [0.0; 4];
    let (x, y) = (x.as_chunks::<4>().0, y.as_chunks::<4>().0);
    for (x, y) in x.iter().zip(y) {
        for n in 0..4 {
            sums[n] += x[n] * y[n];
        }
    }
    sums.iter().sum()
}
// ANCHOR_END: lanes
