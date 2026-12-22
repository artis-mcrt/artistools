#!/bin/sh
# Print the root of the checkout that holds a folder. The argument gives the folder. With no argument, the input is the
# hook input, and its cwd gives the folder.
#
# CLAUDE_PROJECT_DIR can name the main checkout while the session works in a worktree. A check of the main checkout
# then gives errors that the session did not make, and nothing checks the worktree. Thus the folder selects the
# checkout. A folder in a different repository, or no folder, gives the project folder.

set -u

projectdir="${CLAUDE_PROJECT_DIR:-$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)}"

# all the worktrees of one repository share this folder
get_common_dir() {
    git -C "$1" rev-parse --path-format=absolute --git-common-dir 2>/dev/null
}

if [ "$#" -gt 0 ]; then
    folder="$1"
else
    folder="$(jq -r '.cwd // empty' 2>/dev/null)"
fi
if [ -n "$folder" ] && commondir="$(get_common_dir "$folder")" && [ "$commondir" = "$(get_common_dir "$projectdir")" ]; then
    git -C "$folder" rev-parse --show-toplevel && exit 0
fi

printf '%s\n' "$projectdir"
