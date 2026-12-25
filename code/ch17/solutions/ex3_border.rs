//! Exercise 3, solved. `catch_unwind` turns a panic into an `Err`, so
//! there is one `match` for all three cases.
//!
//! `AssertUnwindSafe` is a promise. After a panic, a value may be
//! changed only in part, and the compiler warns about closures that
//! could show it to us. Here `f` owns what it uses, or the caller has
//! to know. `to` is not part of the closure, and this is why it cannot
//! be half written.
//!
//! A destructor may panic as well. A result that is `Copy` has none, and
//! the error is dropped inside of the closure. Only the value of the
//! panic itself is left, and here it is forgotten and not dropped.
//!
//! What would happen without `catch_unwind`? A panic that reaches the
//! end of an `extern "C"` function stops the whole program. That is
//! better than undefined behaviour, but the program is not ours.

use std::panic::{AssertUnwindSafe, catch_unwind};

/// Run `f` and return a number that C understands.
pub fn border<T: Copy, E>(
    to: &mut T,
    f: impl FnOnce() -> Result<T, E>,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| f().map_err(drop))) {
        Ok(Ok(value)) => {
            *to = value;
            0
        }
        Ok(Err(())) => 1,
        Err(panic) => {
            std::mem::forget(panic);
            2
        }
    }
}
