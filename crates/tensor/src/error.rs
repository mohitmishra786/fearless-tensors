//! What can go wrong with the data of a caller.
#![forbid(unsafe_code)]

use std::fmt;

#[non_exhaustive]
// ANCHOR: error
/// Why a function of this library refused its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// This number of dimensions is not supported here.
    Dimensions(usize),
    /// A size or a position does not fit into the address space.
    TooLarge,
    /// The system has no memory for the buffer.
    OutOfMemory,
    /// Two numbers of elements that have to agree do not.
    Count {
        /// The number that the shape needs.
        expected: usize,
        /// The number that the caller gave.
        found: usize,
    },
    /// An index, a range or a step leaves the tensor.
    OutOfRange,
    /// No strides give this shape. The elements have to be copied.
    NeedsCopy,
    /// The elements are not next to each other.
    NotContiguous,
    /// Two indices lead to one element, so nobody may write to it.
    Overlap,
    /// A number is infinite or NaN, and the function needs its size.
    NotFinite,
}
// ANCHOR_END: error

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimensions(n) => {
                write!(f, "{n} dimensions are not supported here")
            }
            Self::TooLarge => write!(f, "a size does not fit"),
            Self::OutOfMemory => write!(f, "out of memory"),
            Self::Count { expected, found } => {
                write!(f, "{expected} elements needed, {found} found")
            }
            Self::OutOfRange => write!(f, "outside of the tensor"),
            Self::NeedsCopy => {
                write!(f, "this shape needs a copy of the elements")
            }
            Self::NotContiguous => {
                write!(f, "the elements are not neighbours")
            }
            Self::Overlap => {
                write!(f, "two indices lead to one element")
            }
            Self::NotFinite => {
                write!(f, "a number is infinite or not a number")
            }
        }
    }
}

impl std::error::Error for TensorError {}
