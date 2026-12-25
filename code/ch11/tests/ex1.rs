#[cfg_attr(feature = "starter", path = "../exercises/ex1_backend.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_backend.rs"
)]
mod answer;

use answer::{Backend, broken};
use tensor::{Packed, TensorError, View, ViewMut, matmul_rows};

struct Rows;
impl Backend for Rows {
    fn name(&self) -> &str {
        "rows"
    }
    fn matmul(
        &mut self,
        a: View<'_, f32>,
        b: View<'_, f32>,
        c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        matmul_rows(a, b, c)
    }
}

/// Adds the products from the last to the first.
struct Backwards(Packed);
impl Backend for Backwards {
    fn name(&self) -> &str {
        "backwards"
    }
    fn matmul(
        &mut self,
        a: View<'_, f32>,
        b: View<'_, f32>,
        c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        let k = b.shape()[0];
        self.0.matmul(
            a.step(1, k - 1, k, -1)?,
            b.step(0, k - 1, k, -1)?,
            c,
        )
    }
}

/// Forgets what was in c.
struct Overwrites;
impl Backend for Overwrites {
    fn name(&self) -> &str {
        "overwrites"
    }
    fn matmul(
        &mut self,
        a: View<'_, f32>,
        b: View<'_, f32>,
        mut c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        c.iter_mut().for_each(|c| *c = 0.0);
        matmul_rows(a, b, c)
    }
}

#[test]
fn finds_the_broken_one() {
    let mut all: Vec<Box<dyn Backend>> = vec![
        Box::new(Rows),
        Box::new(Backwards(Packed::new())),
        Box::new(Overwrites),
    ];
    let names = broken(&mut all, [20, 60, 30]).unwrap();
    assert!(
        !names.iter().any(|n| n == "backwards"),
        "a correct backend was refused"
    );
    assert_eq!(names, ["overwrites"]);
}
