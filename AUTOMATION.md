# 🤖 Automation: a self-updating repo

This repo can update itself **every weekday** with no manual pushing, using
**GitHub Actions** (`.github/workflows/daily-report.yml`). The scheduled job runs
on GitHub's servers — so it works even when your computer is off — pulls the
latest market data, recomputes the optimal portfolio, and commits the refreshed
report and figures back to the repo.

## What the daily job does
`daily_report.py` runs each weekday and:
1. downloads the latest prices for the ETF universe (`yfinance`),
2. recomputes the shrinkage max-Sharpe allocation and its risk metrics,
3. writes `reports/daily/latest.md` (today's snapshot),
4. appends a row to `reports/daily/history.csv` (a growing track record),
5. regenerates the charts in `reports/figures/`.

Because the market data changes daily, every run produces **genuinely new
content** — the commit is meaningful, not an empty "green-square" commit.

## One-time setup (≈2 minutes)

1. **Push the repo once** (see the main README, or run `push_to_github.sh` /
   `push_to_github.bat`). The workflow file goes up with it.
2. In the repo on GitHub: **Settings → Actions → General → Workflow
   permissions** → select **Read and write permissions** → Save.
   (This lets the job push its daily commit. The workflow also requests this via
   `permissions: contents: write`.)
3. **Make the commits count toward your contribution graph.** The workflow
   commits as `sid.dwivedi0612@gmail.com`. For those commits to appear on *your*
   green squares, add and verify that email on GitHub under
   **Settings → Emails**. (Contributions count when the commit author email is
   linked to your account and the commit lands on the default branch.)

That's it. From then on it runs automatically at **22:00 UTC on weekdays**.

## Run it on demand
Go to the **Actions** tab → **Daily portfolio report** → **Run workflow**.
(The `workflow_dispatch` trigger enables this button.)

## Adjust the schedule
Edit the cron line in `.github/workflows/daily-report.yml`:
```yaml
schedule:
  - cron: "0 22 * * 1-5"   # min hour day month weekday, in UTC
```
For example `0 13 * * *` = 13:00 UTC every day. Note GitHub's scheduled runs use
UTC and can be delayed a few minutes under load.

## A note on honesty
Automating commits purely to inflate a contribution graph can read as filler to
a sharp reviewer. This setup is designed to be defensible: it publishes a real,
dated portfolio report backed by live data, so an interviewer clicking in sees a
working data pipeline and a genuine automation — a plus, not padding.

## Growing your profile with *new* projects
For brand-new data-science projects (not just daily updates of this one), the
sustainable pattern is: build the project in Cowork, then push it with the same
one-command script. Each new repo — a forecasting model, an NLP mini-app, an
anomaly detector — adds breadth to your profile. Ask and I'll scaffold the next
one the same way this repo was built.
