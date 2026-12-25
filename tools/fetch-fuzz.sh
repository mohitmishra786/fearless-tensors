#!/bin/sh
# Download the pinned cargo-fuzz for x86-64 Linux and check its hash.
# Usage: fetch-fuzz.sh DESTINATION
set -eu
version=0.13.2
sum=b5b704018b63e0f151c17a057ac53b5111e1db545d1b9f72fee79f08a545931c
name=cargo-fuzz-$version-x86_64-unknown-linux-musl
url=https://github.com/rust-fuzz/cargo-fuzz/releases/download
mkdir -p "$1"
curl -fsSL -o "$1/fuzz.tar.gz" "$url/$version/$name.tar.gz"
echo "$sum  $1/fuzz.tar.gz" | sha256sum -c -
tar xzf "$1/fuzz.tar.gz" -C "$1" cargo-fuzz
rm "$1/fuzz.tar.gz"
"$1/cargo-fuzz" --version
