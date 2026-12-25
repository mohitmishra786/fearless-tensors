//! Packing, and buffers that are used again.

use tensor::testing::{Rng, check_matmul};
use tensor::{Blocks, Packed, Tensor, pack};

#[test]
fn panels() {
    let x = Tensor::from_fn(&[2, 5], |n| n as f32).unwrap();
    let mut to = vec![9.0; 40];
    pack(x.view(), 3, &mut to).unwrap();
    assert_eq!(to, [0., 1., 2., 5., 6., 7., 3., 4., 0., 8., 9., 0.]);
    // The transpose has the columns 0..5 and 5..10.
    pack(x.view().transpose(0, 1).unwrap(), 3, &mut to).unwrap();
    assert_eq!(
        to,
        [0., 5., 0., 1., 6., 0., 2., 7., 0., 3., 8., 0., 4., 9., 0.]
    );
    // Every second row and column: no neighbours at all.
    let gaps = x.view().step(1, 0, 3, 2).unwrap();
    pack(gaps, 2, &mut to).unwrap();
    assert_eq!(to, [0., 2., 5., 7., 4., 0., 9., 0.]);
}

#[test]
fn nothing_to_pack() {
    let mut to = vec![1.0];
    for shape in [[0, 5], [5, 0], [0, 0]] {
        let x = Tensor::<f32>::zeros(&shape).unwrap();
        pack(x.view(), 4, &mut to).unwrap();
        assert!(to.is_empty());
    }
    let x = Tensor::<f32>::zeros(&[3, 3]).unwrap();
    pack(x.view(), 0, &mut to).unwrap();
    assert!(to.is_empty());
    assert!(pack(x.view(), usize::MAX, &mut to).is_err());
    let line = Tensor::<f32>::zeros(&[3]).unwrap();
    assert!(pack(line.view(), 4, &mut to).is_err());
}

/// One `Packed` for products of different sizes. What an earlier one left
/// in the memory must not matter.
#[test]
fn used_again() {
    let mut rng = Rng::new(3);
    let blocks = Blocks { rows: 6, depth: 0, columns: 11 };
    let mut packed = Packed::with_blocks(blocks);
    for [m, k, n] in [[9, 8, 17], [3, 2, 5], [1, 1, 1], [10, 9, 12]] {
        let a = rng.tensor(&[m, k]).unwrap();
        let b = rng.tensor(&[k, n]).unwrap();
        let before = rng.tensor(&[m, n]).unwrap();
        let mut after = before.clone();
        packed.matmul(a.view(), b.view(), after.view_mut()).unwrap();
        check_matmul(a.view(), b.view(), before.view(), after.view())
            .unwrap();
    }
}
