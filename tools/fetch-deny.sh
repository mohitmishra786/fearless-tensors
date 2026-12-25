#!/bin/sh
# Download the pinned cargo-deny for x86-64 Linux and check its hash.
# Usage: fetch-deny.sh DESTINATION
set -eu
version=0.22.3
sum=f035cdae94653ba549241b4ef9e442b35649e9f7f5c1ee462381571763a9ff8c
name=cargo-deny-$version-x86_64-unknown-linux-musl
url=https://github.com/EmbarkStudios/cargo-deny/releases/download
mkdir -p "$1"
curl -fsSL -o "$1/deny.tar.gz" "$url/$version/$name.tar.gz"
echo "$sum  $1/deny.tar.gz" | sha256sum -c -
tar xzf "$1/deny.tar.gz" -C "$1" --strip-components=1 "$name/cargo-deny"
rm "$1/deny.tar.gz"
"$1/cargo-deny" --version
