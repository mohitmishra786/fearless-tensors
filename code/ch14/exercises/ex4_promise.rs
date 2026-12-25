//! Exercise 4. Memory for a promise.
//!
//! A file, or a connection to another computer, starts with 8 bytes
//! that say how long the header is. This function asks for that much
//! memory before it has seen a single byte of the header. Whoever sends
//! eight bytes can make it ask for any amount. Read the header so that
//! the memory grows with the bytes that have arrived.
//!
//! Fails with: bytes at once

use std::io::{self, Read};

/// The header, or an error if it ends too early
pub fn header(mut from: impl Read) -> io::Result<Vec<u8>> {
    let mut length = [0; 8];
    from.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let mut header = vec![0; length as usize];
    from.read_exact(&mut header)?;
    Ok(header)
}
