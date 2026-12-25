//! Exercise 1. Many backends, one test.
//!
//! `Backend` is a trait for anything that can multiply matrices. The
//! function `broken` returns the names of the backends that do not
//! calculate c += a * b. Repair it, so that it accepts a backend that
//! adds the products in another order.
//!
//! Fails with: a correct backend was refused

use tensor::testing::Rng;
use tensor::{TensorError, View, ViewMut, matmul_plain};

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
    let mut expected = before.clone();
    matmul_plain(a.view(), b.view(), expected.view_mut())?;
    let mut names = Vec::new();
    for backend in backends {
        let mut c = before.clone();
        backend.matmul(a.view(), b.view(), c.view_mut())?;
        if c.as_slice() != expected.as_slice() {
            names.push(backend.name().to_string());
        }
    }
    Ok(names)
}
