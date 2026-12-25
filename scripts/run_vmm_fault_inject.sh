#!/usr/bin/env bash
# Standalone reproducible runner for test_vmm_fault_inject.cpp against the actual ncx_kvarena.hpp.
# Usage: ./run_vmm_fault_inject.sh /path/to/Strata/engine/src/nemochonk/ncx/ncx_kvarena.hpp
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HEADER="${1:-}"
if [ -z "$HEADER" ] || [ ! -f "$HEADER" ]; then
  echo "Usage: $0 /path/to/engine/src/nemochonk/ncx/ncx_kvarena.hpp" >&2
  exit 2
fi

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

# Strip only the two HIP runtime header includes so the mock HIP VMM definitions in test_vmm_fault_inject.cpp
# compile directly against the exact VmmBank / KvArena / PoolArena implementation in ncx_kvarena.hpp.
grep -v -E '^#include <hip/hip_runtime\.h>|^#include "ncx_elastic_hip\.hpp"' "$HEADER" > "$TMPDIR/ncx_kvarena_real.hpp"

echo "=== Compiling with -O2 -Wall -Wextra -DNDEBUG (CHECK macro stays active) ==="
g++ -O2 -std=c++17 -Wall -Wextra -DNDEBUG -I"$TMPDIR" "$SCRIPT_DIR/test_vmm_fault_inject.cpp" -o "$TMPDIR/test_vmm_fault_inject"
"$TMPDIR/test_vmm_fault_inject"
