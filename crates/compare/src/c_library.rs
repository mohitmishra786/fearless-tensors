//! The library of the book *Tensor Programming in C*.
#![allow(unsafe_code)]

use std::ffi::{c_int, c_uint, c_void};
use std::ptr;
use tensor::{TensorError, View, ViewMut, sizes};

// ANCHOR: types
/// `tn_tensor` in tensor.h
#[repr(C)]
struct CTensor {
    dims: c_int,
    shape: [usize; 4],
    stride: [isize; 4],
    data: *mut c_void,
    dtype: c_uint,
    owner: c_int,
}

/// `tn_workspace` in matmul.h
#[repr(C)]
struct CWorkspace {
    threads: c_int,
    a: CTensor,
    b: CTensor,
}

unsafe extern "C" {
    unsafe fn tn_matmul(
        c: *mut CTensor,
        a: *const CTensor,
        b: *const CTensor,
        work: *mut CWorkspace,
    ) -> c_uint;
    unsafe fn tn_workspace_free(work: *mut CWorkspace);
}
// ANCHOR_END: types

impl CTensor {
    /// All zero. In C this is `{ 0 }`, a tensor without a buffer.
    fn empty() -> CTensor {
        CTensor {
            dims: 0,
            shape: [0; 4],
            stride: [0; 4],
            data: ptr::null_mut(),
            dtype: 0,
            owner: 0,
        }
    }

    /// A matrix of floats that C may use and must not free
    fn matrix(
        data: *mut f32,
        shape: &[usize],
        strides: &[isize],
    ) -> Self {
        CTensor {
            dims: 2,
            shape: [shape[0], shape[1], 0, 0],
            stride: [strides[0], strides[1], 0, 0],
            data: data.cast(),
            ..CTensor::empty()
        }
    }
}

// ANCHOR: product
/// A product with the threads and the memory of the C library. The
/// buffers belong to C, and `drop` gives them back.
pub struct Product {
    work: CWorkspace,
}

impl Product {
    /// With 0 threads the library chooses.
    pub fn new(threads: usize) -> Result<Product, TensorError> {
        let threads =
            c_int::try_from(threads).or(Err(TensorError::TooLarge))?;
        let (a, b) = (CTensor::empty(), CTensor::empty());
        Ok(Product { work: CWorkspace { threads, a, b } })
    }
}

impl Drop for Product {
    fn drop(&mut self) {
        // SAFETY: only `tn_matmul` has written to `work`, and this is
        // the last use of it.
        unsafe { tn_workspace_free(&mut self.work) }
    }
}
// ANCHOR_END: product

impl Product {
    // ANCHOR: matmul
    /// c += a * b. No matrix may have gaps.
    pub fn matmul(
        &mut self,
        a: View<'_, f32>,
        b: View<'_, f32>,
        c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        let [m, k, n] = sizes(&a, &b, &c)?;
        let matrix = |data, [rows, columns]: [usize; 2]| {
            let strides = [columns as isize, 1];
            CTensor::matrix(data, &[rows, columns], &strides)
        };
        // C reads through these two pointers and never writes.
        let a = matrix(crate::dense(a)?.as_ptr().cast_mut(), [m, k]);
        let b = matrix(crate::dense(b)?.as_ptr().cast_mut(), [k, n]);
        let mut c = c.reshape(&[m * n])?;
        let c = c.row_mut(&[])?.as_mut_ptr();
        let mut c = matrix(c, [m, n]);
        // SAFETY: the three tensors describe slices that live longer
        // than this call, and nobody else can use c. `work` is only
        // changed by the library.
        let status =
            unsafe { tn_matmul(&mut c, &a, &b, &mut self.work) };
        match status {
            0 => Ok(()),
            4 => Err(TensorError::TooLarge),
            5 => Err(TensorError::OutOfMemory),
            s => panic!("tn_matmul refused checked arguments: {s}"),
        }
    }
    // ANCHOR_END: matmul
}
