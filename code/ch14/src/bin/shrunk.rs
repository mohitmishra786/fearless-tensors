//! A file is cut while another program looks at it.
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;

#[cfg(unix)]
// ANCHOR: child
fn look(path: &str) -> std::io::Result<()> {
    let mut options = std::fs::File::options();
    let file = options.read(true).write(true).open(path)?;
    // SAFETY: wrong. The file is cut below.
    let map = unsafe { ch14::map::Mapped::new(&file)? };
    println!("first byte: {}", map.bytes()[0]);
    file.set_len(0)?;
    println!("length of the slice: {}", map.bytes().len());
    println!("last byte: {}", map.bytes()[9999]);
    Ok(())
}
// ANCHOR_END: child

#[cfg(unix)]
fn main() -> std::io::Result<()> {
    if let Some(path) = std::env::args().nth(1) {
        return look(&path);
    }
    let path = std::env::temp_dir().join("fearless-shrunk.bin");
    std::fs::write(&path, [7; 10_000])?;
    let me = std::env::current_exe()?;
    let status = std::process::Command::new(me).arg(&path).status()?;
    println!("ended by signal {:?}", status.signal());
    std::fs::remove_file(path)
}

#[cfg(not(unix))]
fn main() {}
