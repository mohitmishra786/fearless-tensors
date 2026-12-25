# Every use of unsafe in the library

Written by `tools/unsafe_list.py`.

41 uses in 6 files.

## bytes.rs

- `sum`, block: only `all` makes a value of this type, and it has asked the processor for the features of this way.
- `sum`, block: as above.
- `sum`, block: as above.
- `sum`, block: as above.
- `sum`, block: as above.
- `load`, block: the array has the 32 bytes that are read.
- `total`, block: the array has room for 32 bytes.

## cpu.rs

- `dot`, block: a `Cpu` with this level comes from `detect`, which has found AVX2 and FMA.
- `run`, block: as in `dot`, this level is the proof.
- `add_block`, block: as in `dot`, this level is the proof.
- `add_block`, block: the same for NEON.

## neon.rs

- `load`, block: the array has the four elements that are read.
- `store`, block: the array has room for the four elements.

## pool.rs

- `run`, block: the workers use `job` until `running` is 0. We wait for that before we return or panic, and `f` lives longer than this call. Nothing between here and there can panic.

## view_mut.rs

- `ViewMut`, impl: by promise 3 a view is the only way to its elements, like a `&'a mut [T]`, which is `Send` when `T` is.
- `ViewMut`, impl: a shared `ViewMut` only gives out `&T`. So it is like a `&&mut [T]`, which may go to other threads when `T` is `Sync`.
- `get`, block: promise 1 makes the pointer valid. The result borrows `self`, so nobody can write through this view meanwhile, and by promise 3 nobody else can.
- `get_mut`, block: as in `get`, and the result borrows `self` for itself alone, so this is the only reference to the element.
- `row_mut`, block: every position in the range belongs to an element of this view, so promises 1 and 3 hold for the whole slice.
- `view`, block: every position in the range belongs to an element of this view. The slice borrows `self`, so nobody writes to it.
- `next`, block: promise 1 makes the pointer valid for 'a. Each call has another index, so by promise 2 each reference that this iterator gives out leads to another element.

## capi/lib.rs

- `fl_version`, attribute: 
- `fl_error`, attribute: 
- `numbers`, fn: If `start` is not null, `count` values are there, and nobody writes to them during `'a`.
- `numbers`, block: the pointer is not null, it is aligned, and the length fits into the address space. The caller promises the rest.
- `fl_matmul`, attribute: `a` has `m * k` numbers, `b` has `k * n` and `to` has `m * n`, and all of them were written before. During the call nobody else uses them.
- `fl_matmul`, extern: `a` has `m * k` numbers, `b` has `k * n` and `to` has `m * n`, and all of them were written before. During the call nobody else uses them.
- `fl_matmul`, block: the caller promises these sizes.
- `fl_matmul`, block: `check` and `apart` have seen the pointer, and the caller promises the rest.
- `fl_model_new`, attribute: Both buffers have the sizes that are given. Nobody writes to them during the call.
- `fl_model_new`, extern: Both buffers have the sizes that are given. Nobody writes to them during the call.
- `fl_model_new`, block: the caller promises these sizes.
- `fl_model_free`, attribute: `model` is from `fl_model_new`. It was not given back before, and nobody uses it any more.
- `fl_model_free`, extern: `model` is from `fl_model_new`. It was not given back before, and nobody uses it any more.
- `fl_model_free`, block: `Box::into_raw` has made it, and the caller gives it back once.
- `fl_write`, attribute: `model` is from `fl_model_new` and was not given back. `prompt` is a text that ends with a zero byte.
- `fl_write`, extern: `model` is from `fl_model_new` and was not given back. `prompt` is a text that ends with a zero byte.
- `fl_write`, block: the caller promises both, and null is an error.
- `fl_text_free`, attribute: `text` is from `fl_write`. It was not given back before, and it has the same length as then.
- `fl_text_free`, extern: `text` is from `fl_write`. It was not given back before, and it has the same length as then.
- `fl_text_free`, block: `CString::into_raw` has made it, and the caller gives it back once.
