//! No element depends on another one, so everything that happens to an
//! element can happen in one visit. Even the sum has the same bits,
//! because the elements are still added in the same order.
//!
//! A common wrong answer replaces a * x + b by `mul_add`. That is one
//! rounding less, so the result has other bits. A second one adds `x`
//! to the sum before `max`.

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
    let mut sum = 0.0;
    x.walk().for_each(|x| {
        *x = (*x * a + b).max(0.0);
        sum += *x;
    });
    sum
}
