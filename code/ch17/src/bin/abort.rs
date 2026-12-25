//! A panic that tries to leave a function for C.

// ANCHOR: main
extern "C" fn third(numbers: *const f32, count: usize) -> f32 {
    // SAFETY: `main` gives us an array and its length.
    let x = unsafe { std::slice::from_raw_parts(numbers, count) };
    x[2]
}

fn main() {
    let x = [1.0, 2.0];
    let result = std::panic::catch_unwind(|| third(x.as_ptr(), 2));
    println!("we do not get here: {result:?}");
}
// ANCHOR_END: main
