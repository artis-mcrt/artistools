#!/bin/sh
# PostToolUse hook: format and check each edited Rust file.
#
# CI runs `cargo fmt --check` and clippy (see .github/workflows/pytest.yml).
# This hook applies the format here, thus a change needs no second push. clippy
# needs about 1.6 s after a change to a source file, because only the local
# crate compiles again.

set -u

hookinput="$(cat)"

command -v jq >/dev/null 2>&1 || exit 0
command -v cargo >/dev/null 2>&1 || exit 0

# print the checkout of each path of stdin that names a Rust file
get_checkouts() {
    while IFS= read -r filepath; do
        case "$filepath" in
            *.rs) [ -f "$filepath" ] && "$(dirname -- "$0")/get-checkout.sh" "$(dirname -- "$filepath")" ;;
        esac
    done
}

# print each path of stdin that names a Rust file of the crate
keep_rust_files() {
    while IFS= read -r filepath; do
        case "$filepath" in
            "$rustdir"/*.rs) [ -f "$filepath" ] && printf '%s\n' "$filepath" ;;
        esac
    done
}

# a cold rebuild of the dependencies takes much longer than a rebuild of the crate
if command -v timeout >/dev/null 2>&1; then
    withlimit() { timeout 180 "$@"; }
else
    withlimit() { "$@"; }
fi

# check the edited files of one checkout in a subshell, and return 1 if the crate has a problem
check_checkout() (
    projectdir="$1"
    rustdir="$projectdir/rust"
    filepaths="$(printf '%s\n' "$editedfiles" | keep_rust_files)"
    [ -n "$filepaths" ] || exit 0

    cd "$rustdir" || exit 0

    # the edition is that of rust/Cargo.toml, thus rustfmt gives the same result as `cargo fmt`
    reformattedfiles=""
    while IFS= read -r filepath; do
        before="$(cat -- "$filepath")"
        rustfmt --edition 2024 -- "$filepath" >/dev/null 2>&1 </dev/null
        [ "$before" = "$(cat -- "$filepath")" ] || reformattedfiles="$reformattedfiles $filepath"
    done <<EOF
$filepaths
EOF

    lints="$(withlimit cargo clippy --all-features --message-format short -- -D warnings 2>&1)"
    lintstatus=$?

    if [ "$lintstatus" -eq 124 ]; then
        printf 'cargo clippy stopped after 180 s. Run it again in %s.\n' "$rustdir" >&2
        exit 1
    fi

    if [ "$lintstatus" -eq 0 ] && [ -z "$reformattedfiles" ]; then
        exit 0
    fi

    {
        if [ -n "$reformattedfiles" ]; then
            printf 'rustfmt changed%s. Read each file again before you edit it.\n\n' "$reformattedfiles"
        fi
        if [ "$lintstatus" -ne 0 ]; then
            printf 'cargo clippy:\n%s\n\n' "$(printf '%s\n' "$lints" | grep -v '^ *Compiling\|^ *Checking\|^ *Finished')"
            printf 'CI runs clippy with -D warnings and the lints of rust/Cargo.toml. Correct each warning.\n'
        fi
    } >&2

    exit 1
)

# Claude Code and Codex both run this hook, see get-edited-files.sh.
# The cwd of the session can be in a different checkout, and one patch of Codex can change files in several checkouts.
# Thus the edited files select the checkouts, and each checkout gets its own check
editedfiles="$(printf '%s' "$hookinput" | "$(dirname -- "$0")/get-edited-files.sh")"
checkouts="$(printf '%s\n' "$editedfiles" | get_checkouts | sort -u)"
[ -n "$checkouts" ] || exit 0

failed=0
while IFS= read -r checkout; do
    check_checkout "$checkout" </dev/null || failed=1
done <<EOF
$checkouts
EOF

[ "$failed" -eq 0 ] || exit 2
