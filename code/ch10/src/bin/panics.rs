//! What happens to a panic in another thread.
#![forbid(unsafe_code)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use tensor::Pool;

fn main() {
    // ANCHOR: main
    let pool = Pool::new(4);
    let result = catch_unwind(AssertUnwindSafe(|| {
        pool.each(0..100, |_, item| {
            assert_ne!(item, 42, "nobody likes this item");
            Ok::<_, ()>(())
        })
    }));
    println!("panic reached us: {}", result.is_err());
    let sum = std::sync::atomic::AtomicU32::new(0);
    pool.run(&|_| {
        sum.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    println!("threads that still work: {}", sum.into_inner());
    // ANCHOR_END: main
}
