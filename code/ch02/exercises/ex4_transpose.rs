//! Exercise 4. Transpose a square matrix in its own buffer.
//!
//! Fails with: nothing has changed

use tensor::{TensorError, ViewMut};

pub fn transpose_in_place(
    mut matrix: ViewMut<'_, i32>,
) -> Result<(), TensorError> {
    let &[rows, columns] = matrix.shape() else {
        return Err(TensorError::Dimensions(matrix.shape().len()));
    };
    for i in 0..rows {
        for j in 0..columns {
            let upper = matrix[[i, j]];
            matrix[[i, j]] = matrix[[j, i]];
            matrix[[j, i]] = upper;
        }
    }
    Ok(())
}
