//! Exercise 4, solved. `take` ends the input after `length` bytes, and
//! `read_to_end` starts with a small buffer that grows with what it
//! gets. Then the length has to be compared, because an input that ends
//! too early is no error for `read_to_end`.
//!
//! `read_exact` cannot help here. It fills a buffer, so the buffer has
//! to be there first.

use std::io::{self, Read};

/// The header, or an error if it ends too early
pub fn header(mut from: impl Read) -> io::Result<Vec<u8>> {
    let mut length = [0; 8];
    from.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let mut header = Vec::new();
    from.take(length).read_to_end(&mut header)?;
    if header.len() as u64 != length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(header)
}
