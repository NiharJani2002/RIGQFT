#!/bin/sh
# run_all.sh
# Builds and runs all four extension .cpp files and collects every result
# (the programs' own generated .txt reports, plus captured console output)
# into a single "results" directory. Works with plain /bin/sh, no bashisms.
#
# Usage:  ./run_all.sh

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"

FILES="ext1_certified_bessel_propagator ext2_lattice_continuum_bootstrap ext3_certified_bootstrap_ising ext4_nevanlinna_analytic_continuation"

for f in $FILES; do
    src="$f.cpp"
    if [ ! -f "$src" ]; then
        echo "!! skipping $src (not found in $SCRIPT_DIR)"
        continue
    fi

    echo "== building $f =="
    g++ -O3 -march=native -std=c++17 -o "$f" "$src"

    echo "== running $f =="
    ./"$f" > "$RESULTS_DIR/${f}_console.txt" 2>&1
    echo "   exit code: $?"

    # each program already writes its own detailed report file (e.g.
    # ext1_certified_bessel_results.txt); move every .txt report it produced
    # into results/ as well, so results/ ends up with everything.
    for out in "${f%_*}"*_results.txt *_results.txt; do
        [ -f "$out" ] && mv -f "$out" "$RESULTS_DIR/" 2>/dev/null || true
    done
done

# catch-all: sweep any *_results.txt left in the script directory into results/
for out in *_results.txt; do
    [ -f "$out" ] && mv -f "$out" "$RESULTS_DIR/"
done

echo ""
echo "All done. Contents of $RESULTS_DIR:"
ls -la "$RESULTS_DIR"
