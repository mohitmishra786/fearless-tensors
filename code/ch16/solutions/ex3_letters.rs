//! Exercise 3, solved. `from_utf8` tells us how far the text is good,
//! and why it stops there. If `error_len` is `None`, the bytes end in
//! the middle of a letter, and the next token may bring the others.
//! With `Some(n)`, the next `n` bytes are wrong whatever follows.
//!
//! It is not enough to wait for good bytes. After one wrong byte the
//! program would never show anything again. The loop handles any
//! number of wrong bytes, and a letter after them.

/// Add the bytes of a token, and take out the text that is complete.
pub fn complete(rest: &mut Vec<u8>, token: &[u8]) -> String {
    rest.extend_from_slice(token);
    let mut text = String::new();
    loop {
        let (good, wrong) = match std::str::from_utf8(rest) {
            Ok(all) => (all.len(), None),
            Err(error) => (error.valid_up_to(), error.error_len()),
        };
        text.push_str(&String::from_utf8_lossy(&rest[..good]));
        rest.drain(..good + wrong.unwrap_or(0));
        if wrong.is_none() {
            return text;
        }
        text.push('\u{fffd}');
    }
}
