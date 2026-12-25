#[cfg_attr(feature = "starter", path = "../exercises/ex1_saturate.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_saturate.rs"
)]
mod answer;

use ch13::pair;

fn exact<A: Into<i32>, B: Into<i32>>(x: [A; 2], y: [B; 2]) -> i32 {
    let [a, b] = x.map(Into::into);
    let [c, d] = y.map(Into::into);
    a * c + b * d
}

#[test]
fn saturates_by_one() {
    let (x, y) = answer::one_too_many();
    let (exact, found) = (exact(x, y), i32::from(pair(x, y)));
    assert_ne!(
        exact, found,
        "the instruction is right for {x:?} {y:?}"
    );
    assert_eq!(exact - found, 1, "{x:?} {y:?}");
}

#[test]
fn gets_the_wrong_sign() {
    let (x, y) = answer::wrong_sign();
    let size = x.map(i8::unsigned_abs);
    // What _mm256_sign_epi8 does to y
    let turned = [0, 1].map(|i| match x[i].signum() {
        0 => 0,
        1 => y[i],
        _ => y[i].wrapping_neg(),
    });
    let (exact, found) = (exact(x, y), i32::from(pair(size, turned)));
    assert_ne!(
        exact, found,
        "the instruction is right for {x:?} {y:?}"
    );
}
