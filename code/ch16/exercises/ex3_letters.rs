//! Exercise 3. Half a letter.
//!
//! A program shows each token as soon as it is there. Some letters need
//! two, three or four bytes, and a token may end in the middle of one.
//! `rest` keeps the bytes that could not be shown yet. Return all
//! letters that are complete, and leave the others in `rest`.
//!
//! Bytes that can never become a letter turn into U+FFFD.
//!
//! Fails with: a letter was broken

/// Add the bytes of a token, and take out the text that is complete.
pub fn complete(rest: &mut Vec<u8>, token: &[u8]) -> String {
    rest.extend_from_slice(token);
    let text = String::from_utf8_lossy(rest).into_owned();
    rest.clear();
    text
}
