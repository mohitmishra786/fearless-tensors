use std::ffi::c_char;

unsafe extern "C" {
    safe fn cbrt(x: f64) -> f64;
    unsafe fn strlen(s: *const c_char) -> usize;
}

fn main() {
    println!("{}", cbrt(27.0));
    println!("{}", strlen(c"four".as_ptr()));
}
