#!/usr/bin/env bash
# The Linux and Windows runners use the same stable R version. For the
# moving release target, pass the CRAN Windows binary index on stdin.
set -euo pipefail
r="${1:-}"
if [[ "$r" == release ]]; then
  r=$(sed -nE 's@.*href="R-([0-9]+\.[0-9]+\.[0-9]+)-win\.exe".*@\1@p')
  [[ "$r" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Expected one R installer" >&2; exit 1; }
fi
case "$r" in
  4.3.2|4.3.3) tools=43 ;;
  4.4.3) tools=44 ;;
  4.5.1|4.6.*) tools=45 ;;
  *) echo "No toolchain selected for R $r" >&2; exit 1 ;;
esac
[[ "$r" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 1
printf 'EXACT_R=%s\nRTOOLS=%s\n' "$r" "$tools"
