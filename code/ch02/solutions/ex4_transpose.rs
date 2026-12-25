//! Exercise 4. Transpose a square matrix in its own buffer.
//!
//! The starter visits each pair (i, j) and (j, i) twice, and the second
//! swap undoes the first. Only the elements above the diagonal may be
//! visited, so j starts at i + 1.
//!
//! The starter also accepts a matrix that is not square, and panics in
//! the middle of the work. Its transpose has another shape, so it
//! cannot be written into the same view.

use tensor::{TensorError, ViewMut};

pub fn transpose_in_place(
    mut matrix: ViewMut<'_, i32>,
) -> Result<(), TensorError> {
    let &[rows, columns] = matrix.shape() else {
        return Err(TensorError::Dimensions(matrix.shape().len()));
    };
    if rows != columns {
        return Err(TensorError::Count {
            expected: rows,
            found: columns,
        });
    }
    for i in 0..rows {
        for j in i + 1..columns {
            let upper = matrix[[i, j]];
            matrix[[i, j]] = matrix[[j, i]];
            matrix[[j, i]] = upper;
        }
    }
    Ok(())
}
