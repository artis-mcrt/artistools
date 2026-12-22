#!/bin/sh
# PostToolUse hook: format and check each edited Python file.
#
# pyrefly runs only in CI (see .github/workflows/pytest.yml), thus a type error
# stays hidden until a push. This hook gives the same result in under a second.
# The hook examines the edited files. Run `pyrefly check` on the full tree before
# a commit, because a change in one file can cause an error in a different file.
# Claude Code and Codex both run this hook, see get-edited-files.sh.

set -u

hookinput="$(cat)"

command -v uv >/dev/null 2>&1 || exit 0
command -v jq >/dev/null 2>&1 || exit 0

# print the checkout of each path of stdin that names a Python file
get_checkouts() {
    while IFS= read -r filepath; do
        case "$filepath" in
            *.py) [ -f "$filepath" ] && "$(dirname -- "$0")/get-checkout.sh" "$(dirname -- "$filepath")" ;;
        esac
    done
}

# print each path of stdin that names a Python file of the checkout. A file outside it uses different settings, and a
# worktree can be below the main checkout, thus the prefix of the path is not sufficient
keep_python_files() {
    while IFS= read -r filepath; do
        case "$filepath" in
            "$projectdir"/*.py)
                [ -f "$filepath" ] \
                    && [ "$("$(dirname -- "$0")/get-checkout.sh" "$(dirname -- "$filepath")")" = "$projectdir" ] \
                    && printf '%s\n' "$filepath"
                ;;
        esac
    done
}

# --no-sync keeps the hook from a reinstall of the environment at each edit
run() { uv run --no-sync -- "$@"; }

# check one file, write each problem to stderr, and return 1 if the file has a problem
check_file() {
    filepath="$1"
    before="$(cat -- "$filepath")"
    run ruff format --quiet -- "$filepath" >/dev/null 2>&1
    reformatted=0
    [ "$before" = "$(cat -- "$filepath")" ] || reformatted=1

    lint="$(run ruff check --no-fix -- "$filepath" 2>&1)"
    lintstatus=$?

    types="$(run pyrefly check -- "$filepath" 2>&1)"
    typestatus=$?
    types="$(printf '%s\n' "$types" | grep -v '^ *INFO ' )"

    if [ "$lintstatus" -eq 0 ] && [ "$typestatus" -eq 0 ] && [ "$reformatted" -eq 0 ]; then
        return 0
    fi

    {
        if [ "$reformatted" -eq 1 ]; then
            printf 'ruff format changed %s. Read the file again before you edit it.\n\n' "$filepath"
        fi
        if [ "$lintstatus" -ne 0 ]; then
            printf 'ruff check:\n%s\n\n' "$lint"
        fi
        if [ "$typestatus" -ne 0 ]; then
            printf 'pyrefly check:\n%s\n\n' "$types"
        fi
        if [ "$lintstatus" -ne 0 ] || [ "$typestatus" -ne 0 ]; then
            printf 'Correct these errors. Add a suppression only if you cannot correct the problem.\n\n'
        fi
    } >&2
    return 1
}

# check the edited files of one checkout in a subshell, and return 1 if a file has a problem
check_checkout() (
    projectdir="$1"
    filepaths="$(printf '%s\n' "$editedfiles" | keep_python_files)"
    [ -n "$filepaths" ] || exit 0

    cd "$projectdir" || exit 0

    # the Stop hook reads this marker, thus the full tree check runs after a change. Two sessions can work in two
    # checkouts, e.g. a worktree, thus the name of the marker holds a checksum of the folder of the checkout
    checkoutid="$(printf '%s' "$projectdir" | cksum | cut -d ' ' -f 1)"
    touch "${TMPDIR:-/tmp}/artistools-claude-pyedit-$(id -u)-$checkoutid" 2>/dev/null

    # the cwd can be in a different checkout at the stop, thus the Stop hook reads here the edited checkouts of the
    # session
    sessionid="$(printf '%s' "$hookinput" | jq -r '.session_id // empty')"
    if [ -n "$sessionid" ]; then
        printf '%s\n' "$projectdir" \
            >>"${TMPDIR:-/tmp}/artistools-claude-checkouts-$(id -u)-$(printf '%s' "$sessionid" | cksum | cut -d ' ' -f 1)"
    fi

    # the Stop hook reports an environment with no tools
    bindir="${UV_PROJECT_ENVIRONMENT:-.venv}/bin"
    [ -x "$bindir/ruff" ] && [ -x "$bindir/pyrefly" ] || exit 0

    checkoutfailed=0
    while IFS= read -r filepath; do
        check_file "$filepath" </dev/null || checkoutfailed=1
    done <<EOF
$filepaths
EOF
    exit "$checkoutfailed"
)

# the cwd of the session can be in a different checkout, and one patch of Codex can change files in several checkouts.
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

[ "$failed" -eq 0 ] && exit 0
# Claude Code ignores exit code 2 if stdout is empty and stderr contains "No such file", e.g. in an error of uv
printf 'The check of the edited files found errors.\n'
exit 2
