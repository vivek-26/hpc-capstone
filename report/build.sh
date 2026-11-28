#!/usr/bin/env bash
# Build the report PDF with the repository as Typst's root (figures and tables live in E*/).
#   bash report/build.sh          draft: report/main.pdf, unfinished #todo boxes shown
#   bash report/build.sh final    fails if any #todo is left in the text
#   bash report/build.sh watch    rebuild on every save
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
# Only the fonts in report/fonts/ and Typst's built-in ones: the same PDF on every machine.
opts=(--root "$root" --font-path "$here/fonts" --ignore-system-fonts)
case "${1:-draft}" in
  draft) typst compile "${opts[@]}" "$here/main.typ" "$here/main.pdf" ;;
  final) typst compile "${opts[@]}" --input final=true "$here/main.typ" "$here/main.pdf" ;;
  watch) typst watch "${opts[@]}" "$here/main.typ" "$here/main.pdf" ;;
  *) echo "usage: $0 [draft|final|watch]" >&2; exit 2 ;;
esac
