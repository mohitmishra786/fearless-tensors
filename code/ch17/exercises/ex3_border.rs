//! Exercise 3. Nothing leaves but a number.
//!
//! A function for C calls Rust code that may return an error or panic.
//! C understands neither. `border` runs the code and returns 0 if all
//! went well, 1 for an error and 2 for a panic. The result is written
//! to `to`, but only if there is one. If something went wrong, `to`
//! stays as it was.
//!
//! This version knows nothing about panics, and it writes too early.
//!
//! Fails with: the result was changed

/// Run `f` and return a number that C understands.
pub fn border<T: Copy + Default, E>(
    to: &mut T,
    f: impl FnOnce() -> Result<T, E>,
) -> i32 {
    *to = T::default();
    match f() {
        Ok(value) => {
            *to = value;
            0
        }
        Err(_) => 1,
    }
}
