//! One line of 35 characters, read through different strides.
#![forbid(unsafe_code)]

use tensor::{Layout, TensorError, View};

// ANCHOR: glyph
/// The letter F, 7 rows of 5 characters.
const GLYPH: &[u8] = b"######....####.#....#....#....#....";
// ANCHOR_END: glyph

fn show(name: &str, view: View<'_, u8>) {
    println!("{name}: {:?}", view.layout());
    let [rows, columns] = view.shape() else {
        unreachable!("all views here have two dimensions");
    };
    for i in 0..*rows {
        let line: String =
            (0..*columns).map(|j| view[[i, j]] as char).collect();
        println!("  {line}");
    }
}

fn main() -> Result<(), TensorError> {
    // ANCHOR: views
    let upright = View::new(GLYPH, Layout::contiguous(&[7, 5])?)?;
    let flat = upright.transpose(0, 1)?;
    let mirror = upright.step(1, 4, 5, -1)?;
    let turned = flat.step(1, 6, 7, -1)?;
    let coarse = upright.step(0, 0, 4, 2)?.step(1, 0, 3, 2)?;
    // ANCHOR_END: views
    show("upright", upright);
    show("transposed", flat);
    show("mirrored", mirror);
    show("turned right", turned);
    show("every second", coarse);
    Ok(())
}
