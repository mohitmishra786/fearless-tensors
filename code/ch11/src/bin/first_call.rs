//! Two functions of the C library.

// ANCHOR: main
use std::ffi::c_char;

unsafe extern "C" {
    safe fn cbrt(x: f64) -> f64;
    unsafe fn strlen(s: *const c_char) -> usize;
}

fn main() {
    println!("{}", cbrt(27.0));
    // SAFETY: the pointer leads to a string that ends with a zero.
    println!("{}", unsafe { strlen(c"four".as_ptr()) });
}
// ANCHOR_END: main
