#!/usr/bin/env bash
# Clone the pinned third-party repositories into third_party/.
#
# Commits come from third_party_pins.json, the single source of truth shared
# with src/teach/provenance.py. third_party/ is gitignored: nothing there is
# part of our history, so every run records these commits in its metadata and
# can be traced back to the exact external code that produced it.
#
# Entries with mode "vendored" (pypibt) are not cloned. Their sources are
# committed under src/teach/vendor/ with the upstream licence; the pin records
# which revision they were taken from.
#
# Prerequisites (Ubuntu 22.04): git, cmake, g++, libboost-all-dev.
# On a cluster without sudo there is no apt. Install the build tools from
# conda-forge instead:
#     conda install -c conda-forge cmake boost-cpp
# and point EECBS's CMake at them with -DBOOST_ROOT="$CONDA_PREFIX".

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pins="${repo_root}/third_party_pins.json"
[ -f "${pins}" ] || { echo "ERROR: missing ${pins}" >&2; exit 1; }

read_pins() {
    python3 -c '
import json, sys
with open(sys.argv[1]) as fh:
    pins = json.load(fh)
for name, spec in pins.items():
    print("\t".join([name, spec["mode"], spec["url"], spec["commit"], spec["path"]]))
' "${pins}" | tr -d '\r'
    # tr strips CR: run under Git Bash on Windows, python3 writes CRLF and the
    # trailing field would otherwise carry a \r into the clone path.
}

clone_pinned() {
    local url="$1" commit="$2" dest="$3" name="$4"
    if [ -d "${dest}/.git" ]; then
        local have
        have="$(git -C "${dest}" rev-parse HEAD)"
        if [ "${have}" = "${commit}" ]; then
            echo "ok        ${name} already at ${commit:0:12}"
            return 0
        fi
        echo "updating  ${name}: ${have:0:12} -> ${commit:0:12}"
        git -C "${dest}" fetch --quiet origin
    else
        echo "cloning   ${name}"
        git clone --quiet "${url}" "${dest}"
    fi
    git -C "${dest}" -c advice.detachedHead=false checkout --quiet "${commit}"
    local got
    got="$(git -C "${dest}" rev-parse HEAD)"
    if [ "${got}" != "${commit}" ]; then
        echo "ERROR: ${name} is at ${got}, expected ${commit}" >&2
        exit 1
    fi
    echo "ok        ${name} at ${commit:0:12}"
}

while IFS=$'\t' read -r name mode url commit path; do
    dest="${repo_root}/${path}"
    case "${mode}" in
        clone)
            mkdir -p "$(dirname "${dest}")"
            clone_pinned "${url}" "${commit}" "${dest}" "${name}"
            ;;
        vendored)
            if [ -d "${dest}" ]; then
                echo "ok        ${name} vendored at ${path} (pin ${commit:0:12})"
            else
                echo "pending   ${name} not vendored yet at ${path} (pin ${commit:0:12})"
            fi
            ;;
        *)
            echo "ERROR: unknown mode '${mode}' for ${name}" >&2
            exit 1
            ;;
    esac
done < <(read_pins)
