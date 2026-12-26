#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Configures git core.hooksPath to .githooks and verifies executable permissions.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR/.." rev-parse --show-toplevel)"
HOOKS_DIR="$REPO_ROOT/.githooks"
PRE_PUSH="$HOOKS_DIR/pre-push"

if [ ! -f "$PRE_PUSH" ]; then
    echo "[install_git_hooks] ERROR: Missing hook script at $PRE_PUSH" >&2
    exit 1
fi

chmod +x "$PRE_PUSH"
git -C "$REPO_ROOT" config core.hooksPath .githooks

configured_path="$(git -C "$REPO_ROOT" config --get core.hooksPath)"
if [ "$configured_path" != ".githooks" ]; then
    echo "[install_git_hooks] ERROR: Expected core.hooksPath=.githooks, got '$configured_path'" >&2
    exit 1
fi

if [ ! -x "$PRE_PUSH" ]; then
    echo "[install_git_hooks] ERROR: $PRE_PUSH is not executable." >&2
    exit 1
fi

echo "[install_git_hooks] Verified:"
echo "  repo_root      = $REPO_ROOT"
echo "  core.hooksPath = $configured_path"
echo "  pre-push       = $PRE_PUSH (executable)"
