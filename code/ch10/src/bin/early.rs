//! A pool that can leave too early.

use std::panic::catch_unwind;
use std::thread;
use std::time::Duration;

// ANCHOR: early
/// Run `f` here and in a second thread.
fn both(f: &(dyn Fn(usize) + Sync)) {
    // SAFETY: we wait for the thread before we return.
    let f = unsafe {
        std::mem::transmute::<
            &(dyn Fn(usize) + Sync),
            &'static (dyn Fn(usize) + Sync),
        >(f)
    };
    let other = thread::spawn(move || {
        thread::sleep(Duration::from_secs(1)); // it starts late
        f(1)
    });
    f(0);
    other.join().unwrap();
}

fn main() {
    let result = catch_unwind(|| {
        let text = String::from("still here?");
        both(&|thread| match thread {
            0 => panic!("something else is wrong"),
            _ => println!("{text}"),
        });
    });
    assert!(result.is_err());
    thread::sleep(Duration::from_secs(2));
}
// ANCHOR_END: early
