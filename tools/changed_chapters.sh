#!/bin/sh
# Print the chapters to test as words, for example "05 06".
# Usage: changed_chapters.sh all | changed_chapters.sh BASE_COMMIT
# A change to the library or to shared files means every chapter from the
# first one that changed on. Without any code change it is the last one.
set -eu
cd "$(dirname "$0")/.."
all=$(ls -d code/ch* | sed 's|code/ch||')
pick=$all
if [ "$1" != all ] && git cat-file -e "$1^{commit}" 2> /dev/null; then
    files=$(git diff --name-only "$1" HEAD)
    if ! echo "$files" | grep -qE '^(Cargo\.|rust-toolchain|crates/tensor/|tools/capture)'; then
        pick=$(echo "$files" |
               sed -n 's/^\(code\|results\)\/ch\([0-9A-Z]*\)\/.*/\2/p' | sort -u)
        [ -n "$pick" ] || pick=$(echo "$all" | tail -1)
    fi
fi
echo $pick
