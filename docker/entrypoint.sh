#!/bin/sh
# Power mode MAXN SUPER and locked clocks (spec "Device settings"). `nvpmodel -q` lists
# the mode IDs on your board; set HI_NVPMODEL to override the lookup.
if command -v nvpmodel >/dev/null 2>&1; then
  MODE="${HI_NVPMODEL:-$(nvpmodel -p --verbose 2>/dev/null | awk -F'[: ]+' '/POWER_MODEL/ && /MAXN_SUPER/ {print $4; exit}')}"
  [ -n "$MODE" ] && nvpmodel -m "$MODE" >/dev/null 2>&1
  command -v jetson_clocks >/dev/null 2>&1 && jetson_clocks >/dev/null 2>&1
fi
exec "$@"
