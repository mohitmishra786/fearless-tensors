//! A shared reference to a file that somebody changes.
#[cfg(unix)]
// ANCHOR: main
fn main() -> std::io::Result<()> {
    let path = std::env::temp_dir().join("fearless-changed.bin");
    std::fs::write(&path, "one")?;
    let file = std::fs::File::open(&path)?;
    // SAFETY: wrong. We are going to change the file.
    let map = unsafe { ch14::map::Mapped::new(&file)? };
    let text: &[u8] = map.bytes();

    println!("{}", String::from_utf8_lossy(black_box(text)));
    let mut again = File::options().write(true).open(&path)?;
    again.write_all(b"two")?;
    println!("{}", String::from_utf8_lossy(black_box(text)));
    std::fs::remove_file(path)
}
// ANCHOR_END: main

#[cfg(unix)]
use std::{fs::File, hint::black_box, io::Write};

#[cfg(not(unix))]
fn main() {}
