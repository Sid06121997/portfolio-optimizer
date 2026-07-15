# 🔎 Provenance & copy detection

This project is **open source under Apache-2.0**, which means others *may* reuse
it — but only if they keep the copyright notice and state their changes. To make
unauthorized copies findable, every source file carries a unique fingerprint.

## The watermark
```
PFOPT-SID-00B3A52CD9B34AD1
```
It appears in:
- a comment header at the top of every `.py` file,
- the machine-readable `src/__init__.py` (`__watermark__`),
- the `NOTICE` file.

This exact string is astronomically unlikely to occur anywhere else, so if it
shows up in someone else's repository, they copied this code.

## How to check for copies
Run the helper script:
```bash
./check_for_copies.sh        # macOS / Linux / Git Bash
check_for_copies.bat         # Windows CMD
```
Or search manually on GitHub:
<https://github.com/search?q=%22PFOPT-SID-00B3A52CD9B34AD1%22&type=code>

(Fastest results if you have the GitHub CLI: `gh auth login`, then the script
uses `gh search code`.)

## What protects you
1. **License (Apache-2.0):** legally requires attribution; removing your
   copyright header is a license violation.
2. **Watermark:** lets you *find* copies even if someone pastes the code into a
   new repo without forking.
3. **Git history:** your commit timestamps are public proof you published first —
   the strongest evidence in any dispute.

> Note: no license or watermark can *prevent* copying of public code. These
> measures make copying legally risky and technically detectable — which is the
> realistic goal for an open-source project.
