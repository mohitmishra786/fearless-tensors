//! All orders give the same matrix, and the cache counts correctly.

use ch06::cache::{Cache, simulate};
use ch06::{ORDERS, Product, ijp_sum, transpose};
use tensor::testing::Rng;

#[test]
fn same_result() {
    let mut rng = Rng::new(1);
    for n in 0..20 {
        // Small whole numbers, so that no order rounds.
        let mut random = || {
            (0..n * n)
                .map(|_| rng.below(9) as f32)
                .collect::<Vec<f32>>()
        };
        let (a, b, start) = (random(), random(), random());
        let mut expected = start.clone();
        for i in 0..n {
            for j in 0..n {
                for p in 0..n {
                    expected[i * n + j] += a[i * n + p] * b[p * n + j];
                }
            }
        }
        let more: [(&str, Product); 1] = [("ijp_sum", ijp_sum)];
        for (name, f) in ORDERS.into_iter().chain(more) {
            let mut c = start.clone();
            f(n, &a, &b, &mut c);
            assert_eq!(c, expected, "{name}");
        }
    }
}

#[test]
fn walks() {
    let a: Vec<f32> = (0..20).map(|n| n as f32).collect();
    let mut b = vec![-1.0; 20];
    transpose(4, 5, &a, &mut b);
    assert_eq!(b[..10], [0., 5., 10., 15., -1., 1., 6., 11., 16., -1.]);
}

#[test]
fn small_cache() {
    // Two sets with two lines of 16 bytes each
    let mut cache = Cache::new(64, 2, 16);
    for address in [0, 4, 15] {
        cache.touch(address);
    }
    assert_eq!((cache.touches, cache.misses), (3, 1));
    cache.touch(32); // line 2 goes to set 0, beside line 0
    cache.touch(0);
    assert_eq!(cache.misses, 2);
    cache.touch(64); // line 4 replaces line 2, the older one
    cache.touch(0);
    assert_eq!(cache.misses, 3);
    cache.touch(32);
    assert_eq!(cache.misses, 4);
}

#[test]
fn orders_differ() {
    let count = |order| {
        let mut cache = Cache::new(4096, 8, 64);
        simulate(order, 64, &mut cache);
        cache.misses
    };
    assert!(count("ipj") * 5 < count("ijp"));
    assert!(count("ijp") < count("jpi"));
}
