use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
fn first(x: &[f32]) -> __m256 {
    _mm256_loadu_ps(x.as_ptr())
}

fn main() {}
