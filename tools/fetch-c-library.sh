#!/bin/sh
# Fetch the C library of the book Tensor Programming in C, at the commit
# that chapter 11 compares with. Usage: fetch-c-library.sh [DESTINATION]
set -eu
cd "$(dirname "$0")/.."
dest=${1:-target/tensor-c}
url=https://github.com/mohitmishra786/tensor-programming
commit=47be47ef4d96b4cb967ef0dda96079488ae90eae
if [ "$(git -C "$dest" rev-parse HEAD 2> /dev/null)" = "$commit" ]; then
    if ! git -C "$dest" diff --quiet HEAD; then
        echo "error: $dest was changed. Remove it and try again." >&2
        exit 1
    fi
    exit 0
fi
mkdir -p "$dest"
git -C "$dest" init -q
git -C "$dest" fetch -q --depth 1 "$url" "$commit"
git -C "$dest" checkout -q FETCH_HEAD
test "$(git -C "$dest" rev-parse HEAD)" = "$commit"
