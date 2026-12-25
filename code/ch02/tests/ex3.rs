#[cfg_attr(feature = "starter", path = "../exercises/ex3_rows.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex3_rows.rs")]
mod answer;

use answer::rows_mut;
use tensor::Tensor;

#[test]
fn each_row_gets_its_number() {
    let mut t = Tensor::<i32>::zeros(&[3, 2]).unwrap();
    let rows: Vec<_> = rows_mut(t.view_mut()).collect();
    assert_eq!(rows.len(), 3, "all three rows");
    for (number, mut row) in (1..).zip(rows) {
        row.row_mut(&[0]).unwrap().fill(number);
    }
    assert_eq!(t.as_slice(), [1, 1, 2, 2, 3, 3]);
}

#[test]
fn columns_are_rows_of_the_transpose() {
    let mut t = Tensor::<i32>::zeros(&[2, 3]).unwrap();
    let turned = t.view_mut().transpose(0, 1).unwrap();
    for (number, column) in (1..).zip(rows_mut(turned)) {
        for x in column {
            *x = number;
        }
    }
    assert_eq!(t.as_slice(), [1, 2, 3, 1, 2, 3], "all three rows");
}

#[test]
fn no_rows() {
    let mut t = Tensor::<i32>::zeros(&[0, 3]).unwrap();
    assert_eq!(rows_mut(t.view_mut()).count(), 0);
}
