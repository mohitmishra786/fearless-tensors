//! Bytes from outside, and what can be wrong with them.
#![forbid(unsafe_code)]

use crate::{Tensor, TensorError};
use std::fmt;

#[non_exhaustive]
// ANCHOR: error
/// Why a file is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileError {
    /// The header promises another number of bytes than there are.
    Length {
        /// What the header asks for
        needed: usize,
        /// What the file has
        found: usize,
    },
    /// The sizes in the header do not fit into the address space.
    TooLarge,
    /// A number in the header makes no sense.
    Field {
        /// Its name
        name: &'static str,
        /// Its value
        value: i64,
    },
    // ANCHOR_END: error
    // ANCHOR: error_rest
    /// The text of a header is not what it should be.
    Syntax {
        /// The position of the byte
        at: usize,
        /// What should be there
        expected: &'static str,
    },
    /// Something is wrong with one of the tensors.
    Tensor {
        /// Its name
        name: String,
        /// What is wrong
        problem: &'static str,
    },
    /// The numbers were all right, but there was no memory for them.
    Memory(TensorError),
}
// ANCHOR_END: error_rest

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length { needed, found } => write!(
                f,
                "the header needs {needed} bytes, the file has {found}"
            ),
            Self::TooLarge => write!(f, "a size does not fit"),
            Self::Field { name, value } => {
                write!(f, "the header says {name} = {value}")
            }
            Self::Syntax { at, expected } => {
                write!(f, "byte {at}: expected {expected}")
            }
            Self::Tensor { name, problem } => {
                write!(f, "tensor {name:?}: {problem}")
            }
            Self::Memory(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for FileError {}

impl From<TensorError> for FileError {
    fn from(error: TensorError) -> FileError {
        FileError::Memory(error)
    }
}

// ANCHOR: product
/// All sizes multiplied, if the result is a `usize`
pub(crate) fn product(sizes: &[usize]) -> Result<usize, FileError> {
    let all = sizes.iter().try_fold(1_usize, |n, &m| n.checked_mul(m));
    all.ok_or(FileError::TooLarge)
}
// ANCHOR_END: product

// ANCHOR: floats
/// A tensor of `f32` from bytes with the lowest one first. The number
/// of bytes must be right.
pub(crate) fn floats(
    shape: &[usize],
    bytes: &[u8],
) -> Result<Tensor<f32>, FileError> {
    let (numbers, rest) = bytes.as_chunks::<4>();
    let count = product(shape)?;
    if numbers.len() != count || !rest.is_empty() {
        let needed = count.checked_mul(4).ok_or(FileError::TooLarge)?;
        return Err(FileError::Length { needed, found: bytes.len() });
    }
    let mut tensor = Tensor::zeros(shape)?;
    let all = tensor.as_mut_slice().iter_mut().zip(numbers);
    all.for_each(|(to, from)| *to = f32::from_le_bytes(*from));
    Ok(tensor)
}
// ANCHOR_END: floats
