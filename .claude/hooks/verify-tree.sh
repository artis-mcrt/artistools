#!/bin/sh
# Stop hook: check the full Python tree after a change.
#
# The PostToolUse hook examines one file. A change to a signature can cause an
# error in a different file, and only a check of the full tree finds it. The
# hook also finds a Python change that a command of Bash made, see the state below.
# AGENTS.md makes both type checkers necessary. prek runs ty, but pyrefly runs
# only in CI, thus this hook is the one place where both run before a push.
#
# Timings on the full tree: ruff 0.5 s, ty 0.5 s, pyrefly 4.1 s.

set -u

hookinput="$(cat)"

# Codex reads a JSON object from the stdout of a Stop hook, and Claude Code accepts one too, thus each stop with no
# error prints an empty object
allow_stop() {
    printf '{}\n'
    exit 0
}

# a second block would repeat without end, thus stop after the first one
if printf '%s' "$hookinput" | jq -e '.stop_hook_active == true' >/dev/null 2>&1; then
    allow_stop
fi

command -v uv >/dev/null 2>&1 || allow_stop

# check one checkout in a subshell, write each problem to stderr, and return 1 if the checkout has a problem
check_checkout() (
projectdir="$1"
cd "$projectdir" 2>/dev/null || exit 0
# two sessions can work in two checkouts, e.g. a worktree, thus each checkout has its own marker and state
checkoutid="$(printf '%s' "$projectdir" | cksum | cut -d ' ' -f 1)"
marker="${TMPDIR:-/tmp}/artistools-claude-pyedit-$(id -u)-$checkoutid"
statefile="${TMPDIR:-/tmp}/artistools-claude-pystate-$(id -u)-$checkoutid"

# the marker makes the next stop check the tree again, also in a new session, until the errors go
fail_check() {
    touch "$marker" 2>/dev/null
    exit 1
}

# The PostToolUse hook writes the marker after an Edit or a Write. A command of Bash can also change a Python file,
# e.g. with sed or a script, and no hook sees that change. Thus the state also holds the commit and a checksum of the
# Python changes, and a different state runs the check. The commits since the last check count only if they change
# a Python file
head="$(git rev-parse HEAD 2>/dev/null)"
# a rename of an untracked file keeps its bytes, thus the names of the untracked files also go in the checksum
changes="$({ git diff HEAD -- '*.py'; git ls-files --others --exclude-standard -- '*.py'; \
    git ls-files --others --exclude-standard -z -- '*.py' | xargs -0 cat 2>/dev/null; } | cksum | cut -d ' ' -f 1)"
state="$head $changes"
laststate="$(cat -- "$statefile" 2>/dev/null)"
lasthead="${laststate%% *}"
printf '%s' "$state" >"$statefile" 2>/dev/null

needscheck=0
hasmarker=""
[ -f "$marker" ] && hasmarker=1 && needscheck=1
rm -f "$marker"
if [ -n "$laststate" ] && [ "$state" != "$laststate" ]; then
    if [ "${laststate#* }" != "$changes" ]; then
        needscheck=1
    elif [ -n "$(git diff --name-only "$lasthead" "$head" -- '*.py' 2>/dev/null)" ]; then
        needscheck=1
    fi
fi
# the first stop of a checkout has no state. A command of Bash can commit a Python change before that stop, thus
# the first stop runs the check
[ -z "$laststate" ] && needscheck=1
[ "$needscheck" -eq 1 ] || exit 0

# a new worktree has no .venv. uv then takes a tool from PATH, and the type checkers report each import as an error
envdir="${UV_PROJECT_ENVIRONMENT:-.venv}"
case "$envdir" in
    /*) ;;
    *) envdir="$projectdir/$envdir" ;;
esac
missingtools=""
for tool in ruff ty pyrefly; do
    [ -x "$envdir/bin/$tool" ] || missingtools="$missingtools $tool"
done
if [ -n "$missingtools" ]; then
    # a session that changed no Python file needs no check, thus it needs no .venv
    if [ -z "$hasmarker" ] && [ -z "$(git status --porcelain -- '*.py' 2>/dev/null)" ] \
        && branchchanges="$(git diff --name-only origin/main...HEAD -- '*.py' 2>/dev/null)" && [ -z "$branchchanges" ]; then
        exit 0
    fi
    printf 'The hook did not check the Python files, because %s does not hold these tools:%s.\n' "$envdir" "$missingtools" >&2
    printf 'Run `uv sync --all-extras --frozen` in %s. Then run ruff, ty, and pyrefly.\n' "$projectdir" >&2
    fail_check
fi

run() { uv run --no-sync -- "$@"; }

lint="$(run ruff check --no-fix 2>&1)"; lintstatus=$?

# a personal ~/.config/ty/ty.toml can add extra search paths that shadow this checkout, e.g. the
# main checkout shadows a worktree. CI reads no personal configuration, thus this check reads none
tycheck="$(XDG_CONFIG_HOME="${TMPDIR:-/tmp}/artistools-hook-no-user-config" uv run --no-sync -- ty check 2>&1)"; tystatus=$?

# the git ignore files hide every path below .claude/worktrees, thus a plain pyrefly check in a
# worktree finds no files and checks nothing. The explicit file list makes pyrefly check the tree
# CI checks an untracked file as well, thus the list holds those files.
# sort -u drops a name that both commands give. The pathspec leaves out the conflict copies that
# iCloud writes, e.g. "core 2.py", because those files are no part of the tree
pyreflycheck="$({ git ls-files -z -- '*.py' ':(exclude)* [0-9].py'; \
    git ls-files -z --others --exclude-standard -- '*.py' ':(exclude)* [0-9].py'; } \
    | sort -z -u | xargs -0 uv run --no-sync -- pyrefly check 2>&1)"; pyreflystatus=$?
pyreflycheck="$(printf '%s\n' "$pyreflycheck" | grep -v '^ *INFO ')"

if [ "$lintstatus" -eq 0 ] && [ "$tystatus" -eq 0 ] && [ "$pyreflystatus" -eq 0 ]; then
    exit 0
fi

{
    printf 'The full tree check of %s found errors.\n' "$projectdir"
    printf 'A change in one file can cause an error in a different file.\n\n'
    [ "$lintstatus" -ne 0 ] && printf 'ruff check:\n%s\n\n' "$lint"
    [ "$tystatus" -ne 0 ] && printf 'ty check:\n%s\n\n' "$tycheck"
    [ "$pyreflystatus" -ne 0 ] && printf 'pyrefly check:\n%s\n\n' "$pyreflycheck"
    printf 'Correct these errors. Both type checkers must give no errors.\n'
} >&2

fail_check
)

sessionid="$(printf '%s' "$hookinput" | jq -r '.session_id // empty' 2>/dev/null)"
checkoutsfile="${TMPDIR:-/tmp}/artistools-claude-checkouts-$(id -u)-$(printf '%s' "$sessionid" | cksum | cut -d ' ' -f 1)"
# the session can edit a file of one checkout and stop in a different one, thus the list holds each edited checkout
checkouts="$({ printf '%s' "$hookinput" | "$(dirname -- "$0")/get-checkout.sh"; \
    [ -n "$sessionid" ] && cat -- "$checkoutsfile" 2>/dev/null; } | awk '!seen[$0]++')"

failedcheckouts=""
while IFS= read -r checkout; do
    check_checkout "$checkout" </dev/null || failedcheckouts="$failedcheckouts$checkout
"
done <<EOF
$checkouts
EOF

if [ -z "$failedcheckouts" ]; then
    rm -f "$checkoutsfile"
    allow_stop
fi
[ -n "$sessionid" ] && printf '%s' "$failedcheckouts" >"$checkoutsfile"

# Claude Code ignores exit code 2 if stdout is empty and stderr contains "No such file", e.g. in an error of uv
printf 'The full tree check did not pass.\n'
exit 2
