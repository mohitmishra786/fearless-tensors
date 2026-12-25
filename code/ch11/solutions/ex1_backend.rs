//! Exercise 1. Many backends, one test.
//!
//! `Backend` is a trait for anything that can multiply matrices. The
//! function `broken` returns the names of the backends that do not
//! calculate c += a * b.
//!
//! Another order of the additions gives other last digits. That is not a
//! mistake, so an exact comparison refuses good libraries. `check_matmul`
//! compares each element with the error bound of chapter 3. It takes the
//! old content of c, so it also finds a backend that forgets it.

use tensor::testing::{Rng, check_matmul};
use tensor::{TensorError, View, ViewMut};

pub trait Backend {
    fn name(&self) -> &str;
    /// c += a * b
    fn matmul(
        &mut self,
        a: View<'_, f32>,
        b: View<'_, f32>,
        c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError>;
}

pub fn broken(
    backends: &mut [Box<dyn Backend>],
    [m, k, n]: [usize; 3],
) -> Result<Vec<String>, TensorError> {
    let mut rng = Rng::new(1);
    let (a, b) = (rng.tensor(&[m, k])?, rng.tensor(&[k, n])?);
    let before = rng.tensor(&[m, n])?;
    let mut names = Vec::new();
    for backend in backends {
        let mut c = before.clone();
        backend.matmul(a.view(), b.view(), c.view_mut())?;
        let result =
            check_matmul(a.view(), b.view(), before.view(), c.view());
        if result.is_err() {
            names.push(backend.name().to_string());
        }
    }
    Ok(names)
}
