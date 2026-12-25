//! Exercise 2. Three loops, one pass.
//!
//! `prepare` walks through its numbers three times. For numbers that do
//! not fit into a cache, each walk loads all of them again. Do the same
//! with one call of `walk`. The result has to have the same bits.
//!
//! Fails with: 3 walks through the memory

/// Numbers that count how often somebody walks through them
pub struct Numbers {
    pub data: Vec<f32>,
    pub walks: usize,
}

impl Numbers {
    pub fn walk(&mut self) -> std::slice::IterMut<'_, f32> {
        self.walks += 1;
        self.data.iter_mut()
    }
}

/// x = max(a * x + b, 0). Returns the sum of the new numbers.
pub fn prepare(x: &mut Numbers, a: f32, b: f32) -> f32 {
    x.walk().for_each(|x| *x *= a);
    x.walk().for_each(|x| *x = (*x + b).max(0.0));
    let mut sum = 0.0;
    x.walk().for_each(|x| sum += *x);
    sum
}
