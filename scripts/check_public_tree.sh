#!/usr/bin/env bash

set -euo pipefail

readonly BLOCKED_MESSAGE="Blocked: local machine identity was found in public text."

mode="staged"
allowlist=""
declare -a explicit_paths=()

while (($#)); do
    case "$1" in
        --staged|--tracked)
            mode="${1#--}"
            shift
            ;;
        --allowlist)
            if (($# < 2)); then
                printf '%s\n' "Usage: $0 [--staged|--tracked|--paths FILE...] [--allowlist FILE]" >&2
                exit 2
            fi
            allowlist="$2"
            shift 2
            ;;
        --paths)
            mode="paths"
            shift
            explicit_paths=("$@")
            break
            ;;
        *)
            printf '%s\n' "Usage: $0 [--staged|--tracked|--paths FILE...] [--allowlist FILE]" >&2
            exit 2
            ;;
    esac
done

if [[ "$mode" == "paths" && ${#explicit_paths[@]} -eq 0 ]]; then
    exit 0
fi

repository_root=""
if [[ "$mode" != "paths" ]]; then
    repository_root="$(git rev-parse --show-toplevel)"
    if [[ -z "$allowlist" && -f "$repository_root/.public-text-allowlist" ]]; then
        allowlist="$repository_root/.public-text-allowlist"
    fi
fi

declare -a paths=()
case "$mode" in
    staged)
        while IFS= read -r -d '' path; do
            paths+=("$repository_root/$path")
        done < <(git -C "$repository_root" diff --cached --name-only --diff-filter=ACMR -z)
        ;;
    tracked)
        while IFS= read -r -d '' path; do
            paths+=("$repository_root/$path")
        done < <(git -C "$repository_root" ls-files -z)
        ;;
    paths)
        paths=("${explicit_paths[@]}")
        ;;
esac

is_allowlisted() {
    local candidate="$1"
    local relative_candidate="$candidate"
    if [[ -n "$repository_root" && "$candidate" == "$repository_root/"* ]]; then
        relative_candidate="${candidate#"$repository_root/"}"
    fi
    [[ -n "$allowlist" && -f "$allowlist" ]] || return 1
    grep -Fqx -- "$candidate" "$allowlist" || grep -Fqx -- "$relative_candidate" "$allowlist"
}

contains_private_text() {
    local candidate="$1"
    LC_ALL=C grep -Eq \
        'hf_[[:alnum:]]{20,}|github_pat_[[:alnum:]_]{20,}|ghp_[[:alnum:]]{20,}|/home/[[:alnum:]_.-]+/|/Users/[[:alnum:]_.-]+/|(^|[^[:alnum:]])[[:alpha:]]:[\\/][^[:space:]]|Co-authored-by:' \
        "$candidate"
}

for path in "${paths[@]}"; do
    [[ -f "$path" ]] || continue
    is_allowlisted "$path" && continue
    grep -Iq . "$path" || continue
    if contains_private_text "$path"; then
        printf '%s\n' "$BLOCKED_MESSAGE" >&2
        exit 1
    fi
done

exit 0
