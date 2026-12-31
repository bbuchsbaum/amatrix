#!/usr/bin/env bash
# Print the two signed packages for the macOS ARM64 compatibility runner.
# For "release", read the current CRAN binary index from standard input.
set -euo pipefail
case "${1:-}" in
  4.3.2|4.3.3|4.4.3) fortran=12.2 ;;
  4.5.1|release) fortran=14.2 ;;
  *) echo "Unsupported R version" >&2; exit 1 ;;
esac
if [[ "$1" == release ]]; then
  binary=$(sed -nE 's@.*href="([a-z0-9-]+-arm64/base/R-[0-9]+\.[0-9]+\.[0-9]+-arm64\.pkg)".*@\1@p')
  # Never install an arbitrary URL or silently pick a different R build.
  [[ -n "$binary" && "$binary" != *$'\n'* ]] || { echo "Expected one R installer" >&2; exit 1; }
else
  binary="big-sur-arm64/base/R-$1-arm64.pkg"
fi
printf 'https://cran.r-project.org/bin/macosx/%s\n' "$binary"
printf 'https://mac.r-project.org/tools/gfortran-%s-universal.pkg\n' "$fortran"
