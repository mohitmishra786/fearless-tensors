//! Which shapes does a view allow without a copy?
#![forbid(unsafe_code)]

use tensor::{Tensor, TensorError, View};

fn attempt(name: &str, view: View<'_, i32>, shape: &[usize]) {
    print!("{name} {:?} as {shape:?}: ", view.shape());
    match view.reshape(shape) {
        Ok(new) => println!("strides {:?}", new.layout().strides()),
        Err(error) => println!("{error}"),
    }
}

fn main() -> Result<(), TensorError> {
    let t = Tensor::from_fn(&[4, 6], |n| n as i32)?;
    let whole = t.view();
    let across = whole.transpose(0, 1)?;
    let left = whole.slice(1, 0..3)?;
    attempt("whole", whole, &[8, 3]);
    attempt("whole", whole, &[2, 2, 6]);
    attempt("transposed", across, &[8, 3]);
    attempt("transposed", across, &[2, 3, 2, 2]);
    attempt("left half", left, &[12]);
    attempt("left half", left, &[2, 2, 3]);
    attempt("left half", left, &[5, 2]);
    Ok(())
}
