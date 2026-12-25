#[cfg_attr(feature = "starter", path = "../exercises/ex4_held.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex4_held.rs")]
mod answer;

use answer::for_all;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

#[test]
fn at_the_same_time() {
    let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let calls = AtomicUsize::new(0);
    for_all(4, 0..12, |_| {
        most.fetch_max(now.fetch_add(1, Relaxed) + 1, Relaxed);
        calls.fetch_add(1, Relaxed);
        std::thread::sleep(Duration::from_millis(20));
        now.fetch_sub(1, Relaxed);
    });
    assert_eq!(calls.into_inner(), 12);
    assert!(most.into_inner() > 1, "only one thread worked at a time");
}
