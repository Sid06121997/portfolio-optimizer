#!/usr/bin/env bash
# Search GitHub for copies of this project by its unique watermark.
# Usage:  ./check_for_copies.sh
set -e
WATERMARK="PFOPT-SID-00B3A52CD9B34AD1"

echo ">> Searching GitHub for the watermark: $WATERMARK"
echo ""

if command -v gh >/dev/null 2>&1; then
    echo ">> Using GitHub CLI (code search):"
    gh search code "$WATERMARK" || echo "(no results, or you need: gh auth login)"
else
    echo ">> GitHub CLI not found. Open this URL in your browser to search:"
    echo "   https://github.com/search?q=%22$WATERMARK%22&type=code"
fi

echo ""
echo ">> Any repo OTHER THAN YOURS that contains this string has copied your code."
echo ">> Your git history is timestamped proof that you published it first."
