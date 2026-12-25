//! OpenBLAS, a library in C and assembly.
#![allow(unsafe_code)]

use crate::cblas;
use std::ffi::{CStr, c_char, c_int};
use tensor::{TensorError, View, ViewMut};

// ANCHOR: extern
#[link(name = "openblas")]
unsafe extern "C" {
    unsafe fn cblas_sgemm(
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
    );
    safe fn openblas_set_num_threads(threads: c_int);
    safe fn openblas_get_corename() -> *const c_char;
}
// ANCHOR_END: extern

// ANCHOR: matmul
/// c += a * b. No matrix may have gaps.
pub fn matmul(
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    // SAFETY: this is the function `cblas_sgemm` of OpenBLAS.
    unsafe { cblas::matmul(cblas_sgemm, a, b, c) }
}
// ANCHOR_END: matmul

/// Use this many threads from now on.
pub fn set_threads(threads: usize) {
    openblas_set_num_threads(c_int::try_from(threads).unwrap_or(1));
}

/// The processor whose kernels it has chosen
pub fn core_name() -> String {
    // SAFETY: OpenBLAS returns a pointer to a constant string.
    let name = unsafe { CStr::from_ptr(openblas_get_corename()) };
    name.to_string_lossy().into_owned()
}
