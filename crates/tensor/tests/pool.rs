//! The pool of threads.
#![forbid(unsafe_code)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use tensor::testing::Rng;
use tensor::{Packed, Parallel, Pool, Tensor};

const ROUNDS: usize = if cfg!(miri) { 5 } else { 500 };

/// Pools that sleep at once, and pools that look for work first
fn pools() -> impl Iterator<Item = Pool> {
    [0, 50].into_iter().flat_map(|spins| {
        (1..=4).map(move |threads| Pool::with_spins(threads, spins))
    })
}

// ANCHOR: once
/// Each thread runs each job once.
#[test]
fn every_thread_once() {
    for pool in pools() {
        let calls = [const { AtomicUsize::new(0) }; 4];
        for _ in 0..ROUNDS {
            pool.run(&|thread| {
                calls[thread].fetch_add(1, Ordering::Relaxed);
            });
        }
        for (thread, calls) in calls.into_iter().enumerate() {
            let expected =
                if thread < pool.threads() { ROUNDS } else { 0 };
            assert_eq!(calls.into_inner(), expected, "{thread}");
        }
    }
}
// ANCHOR_END: once

#[test]
fn every_item_once() {
    for pool in pools() {
        for _ in 0..ROUNDS {
            let mut items = [0; 37];
            let done = pool.each(items.iter_mut(), |_, x| {
                *x += 1;
                Ok::<_, ()>(())
            });
            assert_eq!((items, done), ([1; 37], Ok(())));
        }
    }
}

#[test]
fn errors_come_back() {
    for pool in pools() {
        let done = pool.each(0..20, |_, n| {
            if n == 7 { Err("seven") } else { Ok(()) }
        });
        assert_eq!(done, Err("seven"));
    }
}

/// The panic of any thread comes out of `run`, and the pool still works.
#[test]
fn panics_come_back() {
    for pool in pools() {
        for unlucky in 0..pool.threads() {
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.run(&|thread| {
                    if thread == unlucky {
                        std::panic::panic_any(thread);
                    }
                });
            }));
            let panic = result.unwrap_err();
            assert_eq!(panic.downcast_ref(), Some(&unlucky));
        }
        let calls = AtomicUsize::new(0);
        pool.run(&|_| {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.into_inner(), pool.threads());
    }
}

/// A job may use the pool that runs it. It works alone then.
#[test]
fn a_job_inside_of_a_job() {
    for pool in pools() {
        let calls = AtomicUsize::new(0);
        pool.run(&|_| {
            pool.run(&|_| {
                calls.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(calls.into_inner(), pool.threads());
    }
}

/// Two threads may have a job for the same pool at the same time.
#[test]
fn two_callers() {
    let pool = Pool::new(3);
    let calls = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                for _ in 0..ROUNDS {
                    pool.each(0..5, |_, _| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok::<_, ()>(())
                    })
                    .unwrap();
                }
            });
        }
    });
    assert_eq!(calls.into_inner(), 10 * ROUNDS);
}

/// The same bits as with one thread, also for a product that is used
/// again with another size.
#[test]
fn parallel_product() {
    let sizes = if cfg!(miri) {
        vec![[13, 5, 17]]
    } else {
        vec![[200, 300, 90], [50, 7, 33], [3, 300, 260], [97, 97, 97]]
    };
    for pool in pools() {
        let mut parallel = Parallel::new(&pool).tuned(4, 0);
        for &[m, k, n] in &sizes {
            let mut rng = Rng::new(21);
            let a = rng.tensor(&[m, k]).unwrap();
            let b = rng.tensor(&[k, n]).unwrap();
            let mut one = Tensor::zeros(&[m, n]).unwrap();
            let mut all = Tensor::zeros(&[m, n]).unwrap();
            let (a, b) = (a.view(), b.view());
            Packed::new().matmul(a, b, one.view_mut()).unwrap();
            parallel.matmul(a, b, all.view_mut()).unwrap();
            assert_eq!(one.as_slice(), all.as_slice());
        }
    }
}
