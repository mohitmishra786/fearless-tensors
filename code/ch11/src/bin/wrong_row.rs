//! A product with a wrong distance from one row to the next.

use matrixmultiply::sgemm;

// ANCHOR: main
fn main() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 x 3
    let b = [1.0; 6]; // 3 x 2
    let mut c = [0.0; 4]; // 2 x 2
    let (a, b, c_) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    // SAFETY: the matrices have these sizes.
    unsafe { sgemm(2, 3, 2, 1.0, a, 4, 1, b, 2, 1, 1.0, c_, 2, 1) };
    println!("{c:?}");
}
// ANCHOR_END: main
