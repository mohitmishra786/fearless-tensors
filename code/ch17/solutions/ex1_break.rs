//! Exercise 1, solved. Only two of the eight are harmless.
//!
//! 1. A `match` over both variants no longer covers all cases.
//! 2. Nobody outside can write a `match` without a `_`, so there is
//!    always a place for the new variant.
//! 3. A caller with an array or a part of a `Vec` has no `&Vec`.
//! 4. The field is private, but `Rc` is not `Send`. So the pool is not
//!    `Send` any more, and a program that moves it to a thread fails.
//! 5. `Options { threads: 4 }` misses a field.
//! 6. This one looks more general than before. But `pool(4)` does not
//!    compile: the 4 becomes an `i32`, and an `i32` may be negative.
//! 7. Nobody outside could call it.
//! 8. Everything compiles, and the result is another one. The compiler
//!    cannot help here. Only a test of the library can.

use Verdict::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Fine,
    Breaks,
}

pub const ANSWERS: [Verdict; 8] =
    [Breaks, Fine, Breaks, Breaks, Breaks, Breaks, Fine, Breaks];
