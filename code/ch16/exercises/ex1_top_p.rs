//! Exercise 1. The best few.
//!
//! `draw` can choose any token, and with 32000 of them a bad one comes
//! now and then. The rule "top-p" sorts the tokens by their share, and
//! keeps the best ones until their sum is more than `p`. The others
//! have no chance. Then it draws among the ones that are left, in
//! proportion to their shares.
//!
//! `shares` has a sum of 1. `coin` is a random number from 0 up to 1.
//! This version ignores `p`.
//!
//! Fails with: has no chance

/// Choose a token among the best ones, whose sum is more than `p`.
pub fn top_p(shares: &[f32], _p: f32, coin: f32) -> usize {
    let mut sum = 0.0;
    for (token, share) in shares.iter().enumerate() {
        sum += share;
        if coin < sum {
            return token;
        }
    }
    shares.len() - 1
}
