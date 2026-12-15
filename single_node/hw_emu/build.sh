#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use "bash build.sh run" to build and emulate one token.
set -e
cd "$(dirname "$0")"
exec bash ../build.sh hw_emu "$@"
