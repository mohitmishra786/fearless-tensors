// ANCHOR: docs
//! A small tensor library for one CPU, without dependencies.
//!
//! A [`Tensor`] owns its elements. A [`View`] looks at them, and a
//! [`ViewMut`] writes to them.
//!
//! ```
//! use tensor::{Tensor, matmul_packed};
//!
//! let a = Tensor::from_slice(&[2, 2], &[1.0, 2.0, 3.0, 4.0])?;
//! let b = a.view().transpose(0, 1)?;
//! let mut c = Tensor::zeros(&[2, 2])?;
//! matmul_packed(a.view(), b, c.view_mut())?;
//! assert_eq!(c.as_slice(), [5.0, 11.0, 11.0, 25.0]);
//! # Ok::<(), tensor::TensorError>(())
//! ```
//!
// ANCHOR_END: docs
// ANCHOR: promises
//! # What it promises
//!
//! - No safe function has undefined behaviour, whatever you give it.
//! - Wrong shapes, ranges and files are errors, and not panics. The
//!   exceptions are the operators `[]`, which panic as a slice does.
//! - The results do not depend on the number of threads.
//!
// ANCHOR_END: promises
//! Two views may write to one tensor if they do not overlap.
//!
//! ```
//! use tensor::Tensor;
//!
//! let mut t: Tensor<f32> = Tensor::zeros(&[4, 8])?;
//! let (mut top, mut bottom) = t.view_mut().split_at(0, 1)?;
//! top[[0, 0]] = 1.0;
//! bottom[[2, 7]] = 2.0;
//! # Ok::<(), tensor::TensorError>(())
//! ```
//!
//! Without `split_at` the compiler refuses it.
//!
// ANCHOR: refused
//! ```compile_fail,E0499
//! use tensor::Tensor;
//!
//! let mut t: Tensor<f32> = Tensor::zeros(&[4, 8])?;
//! let (mut top, mut bottom) = (t.view_mut(), t.view_mut());
//! top[[0, 0]] = 1.0;
//! bottom[[2, 7]] = 2.0;
//! # Ok::<(), tensor::TensorError>(())
//! ```
//!
// ANCHOR_END: refused
//! # Features
//!
//! `testing` adds the module `testing`, with random tensors and an
//! error bound. It is off, because it is made for tests, and it may
//! change in every version.
//!
//! Code that needs `unsafe` lives in a few named modules. All others
//! forbid it.
#![deny(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]

mod bytes;
mod cpu;
mod debug;
mod elementwise;
mod error;
mod file;
pub mod functions;
pub mod half;
pub mod kernels;
mod layout;
pub mod llama;
mod matmul;
pub mod model;
#[cfg(target_arch = "aarch64")]
pub mod neon;
mod packed;
mod parallel;
mod pool;
mod quant;
mod safetensors;
mod tensor;
#[cfg(feature = "testing")]
pub mod testing;
pub mod tokenizer;
pub mod transformer;
mod view;
mod view_mut;

pub use bytes::{Bytes, Way};
pub use cpu::{Cpu, Level};
pub use elementwise::{update, zip_with};
pub use error::TensorError;
pub use file::FileError;
pub use layout::{Layout, MAX_DIMS, element_count};
pub use matmul::{matmul_plain, matmul_rows, sizes};
pub use packed::{Blocks, Packed, matmul_packed, pack};
pub use parallel::{Parallel, Split};
pub use pool::Pool;
pub use quant::{QuantRow, QuantView, Quantized};
pub use safetensors::{Kind, SafeTensors};
pub use tensor::{ALIGNMENT, Tensor};
pub use view::View;
pub use view_mut::{IterMut, ViewMut};
