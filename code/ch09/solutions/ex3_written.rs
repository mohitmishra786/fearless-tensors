//! The last line used `a[2]` a second time. `zip` pairs each row with its
//! element, so there is no index to get wrong, and the rows cannot be
//! forgotten either.
//!
//! The common wrong answer is to repair the index and to have no test in
//! which all rows of `a` differ. With equal rows, both kernels are right.

pub fn kernel(a: &[[f32; 4]], b: &[[f32; 8]]) -> [[f32; 8]; 4] {
    let mut tile = [[0.0; 8]; 4];
    for (a, b) in a.iter().zip(b) {
        for (row, a) in tile.iter_mut().zip(a) {
            for (t, b) in row.iter_mut().zip(b) {
                *t += a * b;
            }
        }
    }
    tile
}
