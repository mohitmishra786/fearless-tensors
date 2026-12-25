//! A short borrow stored in a place that promises a long one.

use tensor::{Layout, TensorError, ViewMut};

// ANCHOR: store
/// Put `name` into the first element.
fn store<'s>(mut names: ViewMut<'_, &'s str>, name: &'s str) {
    names[[0]] = name;
}

fn main() -> Result<(), TensorError> {
    let mut names: [&'static str; 2] = ["price", "weight"];
    let layout = Layout::contiguous(&[2])?;
    {
        let made = String::from("size");
        store(ViewMut::new(&mut names, layout)?, &made);
    } // `made` is freed here
    println!("{names:?}");
    Ok(())
}
// ANCHOR_END: store
