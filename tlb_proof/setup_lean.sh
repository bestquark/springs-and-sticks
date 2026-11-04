#!/bin/sh
set -e
export PATH="$HOME/.elan/bin:$PATH"
echo "== versions"; lean --version; lake --version
echo "== lake new lean_tlb math"
[ -d lean_tlb ] || lake new lean_tlb math
cd lean_tlb
echo "== toolchain pinned to:"; cat lean-toolchain
echo "== lake update (fetch Mathlib)"; lake update 2>&1 | tail -5
echo "== cache get"; lake exe cache get 2>&1 | tail -5
echo "== build skeleton"; lake build 2>&1 | tail -5
echo "LEAN SETUP DONE"
