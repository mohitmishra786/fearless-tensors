#[cfg_attr(feature = "starter", path = "../exercises/ex3_common.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_common.rs"
)]
mod answer;

use answer::common;
use tensor::Layout;

type Case<'a> = (&'a [usize], &'a [usize], Option<&'a [usize]>);

#[test]
fn small_shapes() {
    let cases: [Case<'_>; 9] = [
        (&[3, 4], &[3, 4], Some(&[3, 4])),
        (&[3, 1], &[4], Some(&[3, 4])),
        (&[4], &[3, 1], Some(&[3, 4])),
        (&[3, 4], &[], Some(&[3, 4])),
        (&[2, 1, 4], &[3, 1], Some(&[2, 3, 4])),
        (&[1, 5], &[0, 5], Some(&[0, 5])),
        (&[3, 4], &[3], None),
        (&[2], &[3], None),
        (&[0], &[2], None),
    ];
    for (a, b, expected) in cases {
        let found = common(a, b);
        assert_eq!(
            found.as_deref(),
            expected,
            "the shape for {a:?} and {b:?}"
        );
        if let Some(shape) = found {
            for small in [a, b] {
                let layout = Layout::contiguous(small).unwrap();
                assert!(layout.broadcast(&shape).is_ok());
            }
        }
    }
}
