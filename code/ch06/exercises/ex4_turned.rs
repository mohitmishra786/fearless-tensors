//! Exercise 4. Here b is given as its transpose. Find the order of the
//! loops that walks along lines only.
//!
//! Fails with: too many misses

use ch06::cache::Traced;

/// c += a * b, where `bt` is the transpose of b. All are n x n.
pub fn product(n: usize, a: &Traced, bt: &Traced, c: &mut Traced) {
    for i in 0..n {
        for p in 0..n {
            for j in 0..n {
                c.add(i * n + j, a.get(i * n + p) * bt.get(j * n + p));
            }
        }
    }
}
