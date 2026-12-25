//! A pointer does not go to another thread without a promise.

use std::marker::PhantomData;
use std::ptr::NonNull;
use std::thread;

// ANCHOR: threads
struct Element<'a> {
    data: NonNull<f32>,
    borrow: PhantomData<&'a mut f32>,
}

fn write_elsewhere(x: Element<'_>) {
    thread::scope(|s| {
        s.spawn(move || {
            let mut x = x;
            // SAFETY: the pointer came from the borrow.
            unsafe { *x.data.as_mut() = 1.0 }
        });
    });
}
// ANCHOR_END: threads

fn main() {
    let mut number = 0.0;
    let data = NonNull::from(&mut number);
    write_elsewhere(Element { data, borrow: PhantomData });
}
