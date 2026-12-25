//! The same fields with and without `repr(C)`.
#![forbid(unsafe_code)]

use std::mem::offset_of;

// ANCHOR: main
macro_rules! tensor {
    ($name:ident, $(#[$repr:meta])?) => {
        $(#[$repr])?
        #[allow(dead_code)]
        struct $name {
            dims: i32,
            shape: [usize; 4],
            stride: [isize; 4],
            data: *mut f32,
            dtype: u32,
            owner: i32,
        }
    };
}
tensor!(ForC, #[repr(C)]);
tensor!(ForRust,);

fn main() {
    println!("byte of      repr(C)  Rust");
    macro_rules! show {
        ($($field:ident)*) => {$(
            let c = offset_of!(ForC, $field);
            let rust = offset_of!(ForRust, $field);
            println!("{:<12} {c:7} {rust:5}", stringify!($field));
        )*};
    }
    show!(dims shape stride data dtype owner);
}
// ANCHOR_END: main
