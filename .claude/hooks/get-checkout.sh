#!/bin/sh
# Print the root of the checkout where the session works. The input is the hook input.
#
# CLAUDE_PROJECT_DIR can name the main checkout while the session works in a worktree. A check of the main checkout
# then gives errors that the session did not make, and nothing checks the worktree. Thus the cwd of the hook input
# selects the checkout. A cwd in a different repository, or no cwd, gives the project folder.

set -u

projectdir="${CLAUDE_PROJECT_DIR:-$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)}"

# all the worktrees of one repository share this folder
get_common_dir() {
    git -C "$1" rev-parse --path-format=absolute --git-common-dir 2>/dev/null
}

cwd="$(jq -r '.cwd // empty' 2>/dev/null)"
if [ -n "$cwd" ] && commondir="$(get_common_dir "$cwd")" && [ "$commondir" = "$(get_common_dir "$projectdir")" ]; then
    git -C "$cwd" rev-parse --show-toplevel && exit 0
fi

printf '%s\n' "$projectdir"
