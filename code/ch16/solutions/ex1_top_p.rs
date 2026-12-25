//! Exercise 1, solved. We sort the numbers of the tokens and not the
//! shares, because at the end the number is what we want.
//! `total_cmp` can compare every pair of floats, also NaN. The sort is
//! stable, so of two equal shares the first token stays first, and the
//! same coin gives the same token on every machine.
//!
//! The token that lifts the sum above `p` is still kept. A common
//! mistake is to stop before it. With p = 0.1 and a best share of 0.5
//! nothing would be left. The other common mistake is to forget that
//! the shares of the kept tokens have a sum below 1. The coin has to
//! be multiplied by that sum. Otherwise the last token gets too much.

/// Choose a token among the best ones, whose sum is more than `p`.
pub fn top_p(shares: &[f32], p: f32, coin: f32) -> usize {
    let mut order: Vec<usize> = (0..shares.len()).collect();
    order.sort_by(|&a, &b| shares[b].total_cmp(&shares[a]));
    let mut kept = 0;
    let mut sum = 0.0;
    while kept < order.len() && sum <= p {
        sum += shares[order[kept]];
        kept += 1;
    }
    let mut rest = coin * sum;
    for &token in &order[..kept] {
        rest -= shares[token];
        if rest < 0.0 {
            return token;
        }
    }
    order[kept - 1]
}
