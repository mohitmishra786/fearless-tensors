#[cfg_attr(feature = "starter", path = "../exercises/ex2_mask.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex2_mask.rs")]
mod answer;

use answer::mask;

#[test]
fn highest_bits() {
    for n in 0..=8 {
        for (i, m) in mask(n).into_iter().enumerate() {
            assert_eq!(
                m < 0,
                i < n,
                "n = {n}: the highest bit decides"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn real_instruction() {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    fn load(x: &[f32]) -> [f32; 8] {
        assert!(x.len() <= 8);
        let mask = mask(x.len());
        let mut all = [9.0; 8];
        // SAFETY: the masks are 8 numbers. The mask has at most
        // `x.len()` elements, so only elements of `x` are read, and
        // `all` has room for 8 floats.
        unsafe {
            let mask = _mm256_loadu_si256(mask.as_ptr().cast());
            let x = _mm256_maskload_ps(x.as_ptr(), mask);
            _mm256_storeu_ps(all.as_mut_ptr(), x);
        }
        all
    }

    if is_x86_feature_detected!("avx2") {
        // SAFETY: the line above has found AVX2.
        let found = unsafe { load(&[1.0, 2.0, 3.0]) };
        let expected = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(found, expected, "the highest bit decides");
    }
}
