//! Exercise 4. Here b is given as its transpose. Find the order of the
//! loops that walks along lines only.
//!
//! An element of c is the dot product of a row of a with a column of b.
//! A column of b is a row of its transpose. So the order that was the
//! slow one of the chapter, with p inside, now reads two rows.
//!
//! No order is the best one for all matrices. What counts is the stride
//! of each matrix in the inner loop.

use ch06::cache::Traced;

/// c += a * b, where `bt` is the transpose of b. All are n x n.
pub fn product(n: usize, a: &Traced, bt: &Traced, c: &mut Traced) {
    for i in 0..n {
        for j in 0..n {
            for p in 0..n {
                c.add(i * n + j, a.get(i * n + p) * bt.get(j * n + p));
            }
        }
    }
}
