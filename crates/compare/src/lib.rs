//! Matrix products of other libraries, behind safe functions. Each one
//! calculates c += a * b, like the products of `tensor`.
#![deny(unsafe_code)]

#[cfg(feature = "c")]
pub mod c_library;
pub mod cblas;
pub mod faer;
pub mod gemm;
#[cfg(feature = "openblas")]
pub mod openblas;

use tensor::{TensorError, View};

// ANCHOR: dense
/// The elements of a matrix whose rows follow each other without gaps
pub fn dense<'a>(v: View<'a, f32>) -> Result<&'a [f32], TensorError> {
    v.reshape(&[v.len()])?.row(&[])
}
// ANCHOR_END: dense
