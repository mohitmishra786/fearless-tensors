use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
fn twice(x: __m256) -> __m256 {
    _mm256_add_ps(x, x)
}

fn main() {
    let zero = _mm256_setzero_ps();
    let _ = twice(zero);
}
