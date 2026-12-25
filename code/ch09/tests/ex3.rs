#[cfg_attr(feature = "starter", path = "../exercises/ex3_written.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_written.rs"
)]
mod answer;

use answer::kernel;

#[test]
fn each_row() {
    let a: [[f32; 4]; 5] =
        std::array::from_fn(|p| [1.0, 2.0, 3.0, 4.0 + p as f32]);
    let b: [[f32; 8]; 5] = std::array::from_fn(|p| [p as f32 + 1.0; 8]);
    for (r, row) in kernel(&a, &b).iter().enumerate() {
        let sum: f32 = a.iter().zip(&b).map(|(a, b)| a[r] * b[0]).sum();
        assert_eq!(row, &[sum; 8], "row {r} of the tile is wrong");
    }
}
