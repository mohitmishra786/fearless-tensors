//! Every library against the plain product, on random shapes.

use std::ffi::c_int;
use tensor::testing::{check_matmul, check_shapes};
use tensor::{Parallel, Pool, TensorError, View, ViewMut};

type Product<'a> = &'a dyn Fn(
    View<'_, f32>,
    View<'_, f32>,
    ViewMut<'_, f32>,
) -> Result<(), TensorError>;

fn check(product: Product<'_>) {
    let trials = if cfg!(miri) { 10 } else { 200 };
    let largest = if cfg!(miri) { 9 } else { 70 };
    check_shapes(7, trials, largest, |[m, k, n], rng| {
        let mut matrix = |rows, columns| {
            rng.tensor(&[rows, columns]).map_err(|e| e.to_string())
        };
        let (a, b) = (matrix(m, k)?, matrix(k, n)?);
        let before = matrix(m, n)?;
        let mut after = before.clone();
        product(a.view(), b.view(), after.view_mut())
            .map_err(|e| e.to_string())?;
        check_matmul(a.view(), b.view(), before.view(), after.view())
            .map_err(|e| e.to_string())?;
        Ok(())
    });
}

#[test]
fn ours() {
    let pool = Pool::new(3);
    check(&|a, b, c| Parallel::new(&pool).matmul(a, b, c));
}

// The crates use instructions and thread pools that Miri does not know.
#[test]
#[cfg_attr(miri, ignore)]
fn faer() {
    for threads in [1, 3] {
        check(&|a, b, c| compare::faer::matmul(threads, a, b, c));
    }
}

#[test]
fn matrixmultiply() {
    check(&|a, b, c| compare::gemm::matmul(a, b, c));
}

/// `cblas_sgemm` as its documentation describes it, in slow Rust.
unsafe extern "C" fn stand_in(
    order: c_int,
    transpose_a: c_int,
    transpose_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: *const f32,
    row_a: c_int,
    b: *const f32,
    row_b: c_int,
    beta: f32,
    c: *mut f32,
    row_c: c_int,
) {
    // ANCHOR: stand_in
    assert_eq!([order, transpose_a, transpose_b], [101, 111, 111]);
    let at = |i: c_int, row: c_int, j: c_int| (i * row + j) as usize;
    for (i, j) in (0..m).flat_map(|i| (0..n).map(move |j| (i, j))) {
        // SAFETY: as for the function of a BLAS library, the caller
        // promises that these elements exist.
        unsafe {
            let c = c.add(at(i, row_c, j));
            *c *= beta;
            for p in 0..k {
                let (a, b) =
                    (a.add(at(i, row_a, p)), b.add(at(p, row_b, j)));
                *c += alpha * *a * *b;
            }
        }
    }
    // ANCHOR_END: stand_in
}

// ANCHOR: cblas
#[test]
fn cblas() {
    // SAFETY: `stand_in` does what `cblas_sgemm` does.
    check(&|a, b, c| unsafe {
        compare::cblas::matmul(stand_in, a, b, c)
    });
}
// ANCHOR_END: cblas

#[test]
#[cfg(feature = "openblas")]
fn openblas() {
    for threads in [1, 3] {
        compare::openblas::set_threads(threads);
        check(&compare::openblas::matmul);
    }
}

#[test]
#[cfg(feature = "c")]
fn c_library() {
    use std::cell::RefCell;
    for threads in [1, 3] {
        let product =
            compare::c_library::Product::new(threads).unwrap();
        let product = RefCell::new(product);
        check(&|a, b, c| product.borrow_mut().matmul(a, b, c));
    }
}

/// A matrix with gaps is an error and not a wrong result.
#[test]
fn gaps() {
    let a = [1.0_f32; 12];
    let a = View::new(&a, tensor::Layout::contiguous(&[3, 4]).unwrap());
    let a = a.unwrap().slice(1, 0..2).unwrap();
    assert!(compare::dense(a).is_err());
}
