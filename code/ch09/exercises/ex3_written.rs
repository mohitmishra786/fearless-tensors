//! Exercise 3. A kernel that somebody wrote out.
//!
//! The product of a panel of `a` with 4 rows and a panel of `b` with 8
//! columns, a line for each row. One line is wrong. Repair it, or write
//! the kernel so that such a mistake is not possible.
//!
//! Fails with: row 3 of the tile is wrong

pub fn kernel(a: &[[f32; 4]], b: &[[f32; 8]]) -> [[f32; 8]; 4] {
    let mut tile = [[0.0; 8]; 4];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            tile[0][i] += a[0] * b[i];
            tile[1][i] += a[1] * b[i];
            tile[2][i] += a[2] * b[i];
            tile[3][i] += a[2] * b[i];
        }
    }
    tile
}
