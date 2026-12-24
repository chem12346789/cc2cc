#!/usr/bin/env bash
# Run from the repository root; trash is untouched.
set -euo pipefail

cd -- checkpoints
shopt -s nullglob
remove=()
for path in checkpoint_*; do
    [[ -d "$path" || -L "$path" ]] || continue
    case "$path" in
        checkpoint_atom-2725898|checkpoint_atom-3037335|checkpoint_atom-3209615|\
        checkpoint_atom-3362260|checkpoint_atom-377224|checkpoint_atom-377929|\
        checkpoint_atom-378911|checkpoint_atom-518279|checkpoint_atom-82794|\
        checkpoint_atom-2214252|checkpoint_atom-2647768|checkpoint_atom-2751839|\
        checkpoint_atom-35580|checkpoint_atom-4113237|checkpoint_atom-4114139|\
        checkpoint_atom-7297|checkpoint_atom-1385452|checkpoint_dummy) ;;
        *) remove+=("$path") ;;
    esac
done

((${#remove[@]})) || exit 0
printf 'Remove from %s:\n' "$PWD"
printf '  %q\n' "${remove[@]}"
read -r -p 'Press Enter to confirm (any text cancels): ' answer
[[ -z "$answer" ]] || exit 1
rm -rf -- "${remove[@]}"
