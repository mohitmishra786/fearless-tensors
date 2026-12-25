//! The wrong marker type: safe calls leave a name that was freed.

use std::marker::PhantomData;
use std::ptr::NonNull;

// ANCHOR: slot
/// Lends one element for writing. The marker says "for reading".
struct Slot<'a, T> {
    data: NonNull<T>,
    borrow: PhantomData<&'a T>,
}

impl<'a, T> Slot<'a, T> {
    fn new(place: &'a mut T) -> Slot<'a, T> {
        Slot { data: NonNull::from(place), borrow: PhantomData }
    }

    fn set(&mut self, value: T) {
        let _ = self.borrow;
        // SAFETY: not given. `T` may have become a shorter borrow.
        unsafe { *self.data.as_mut() = value }
    }
}

fn store<'s>(mut slot: Slot<'_, &'s str>, name: &'s str) {
    slot.set(name);
}
// ANCHOR_END: slot

// ANCHOR: main
fn main() {
    let mut name: &'static str = "price";
    {
        let made = String::from("size");
        store(Slot::new(&mut name), &made);
    } // `made` is freed here
    println!("{name}");
}
// ANCHOR_END: main
