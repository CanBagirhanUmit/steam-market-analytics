# NOTES.md — Technical Decisions & Interview Defense Log

Fill this in your own words after each session so every modeling decision is fresh for Master's interviews.

## Session 1 — Steam Catalog & SQL
- **Raw game count vs cleaned paid-game analytical universe (and why F2P/shovelware were filtered):**
  - 156,468 raw apps -> **125,039 paid games** -> **76,450 games** in the review-outcome scope.
  - Excluded (first matching reason): zero price 21,297; missing genres 8,438 (mostly playtests); software-only 1,450; missing developer 158; non-game names 82; missing name 3; after snapshot 1. All rows stay in `steam.db` with an `exclusion_reason`.
  - Zero-price apps are out because price tiers and the revenue proxy need a paid price. Low-review "shovelware" is **kept**: removing it would hide flops.
- **Why review KPIs stop at 2024-12-31:** review counts are nearly absent for later releases (zero-review share: 24% in 2025-Q1, 94% in 2025-Q3, 98%+ in 2026). The cutoff leaves about five months for reviews to accumulate. Supply and crowding still use all paid games.
- **Zero-review games (paid, to 2025-05-31, no tags):** 1,061 are confirmed scrape-missing (`recommendations > 0`); 9,273 are potential true zeros. None are dropped. A hit is 500+ reviews, using `recommendations` when the review count is missing.
- **List price:** `Price` is the current sale price, so list price is estimated from `Initial price` or rebuilt from `Discount`. Unusable discounts (5,116 non-numeric, 2 at >= 100) are never used as divisors.
- **Key SQL findings (associations, not causes):**
  - Crowding (+/-14 days, quintiles within release year): no consistent penalty. The most crowded quintile had a lower hit rate than the least crowded in only 4 of 10 years (2015-2024).
  - Market: paid releases rose from 2,182 (2015) to 14,655 (2024); hit share fell from 24.5% to 6.5%.
  - Price tiers (2020-2024): hit share rises from 2.3% under $5 to 49.9% at $30-49.99, then drops to 27.3% at $50+, possibly because of placeholder prices.
  - Developer track record (2015-2024): 46.5% hit share with 2+ prior hits vs 8.1% for first-time developers.
- **Limits to watch:**
  - *Session 2:* sample from releases up to 2024-12-31, or fetch fresh review counts. The Early Access flag only marks games still in Early Access.
  - *Session 3:* the revenue proxy assumes 30 owners per review (uncalibrated) and uses current, not launch, list price. Both `data/external/` tables contain only headers and need verified figures first.
  - *Session 4:* prior games are strictly earlier releases, but their hit status is a snapshot value, not what was known at the target's launch. Tags and list price are snapshot values too. The next-14-day crowding count needs competitors' dates to be known in advance. Treating potential true zeros as non-hits is an assumption: only 0.7% of observed hits lack recommendations, but that is measured on games with reviews.

## Session 2 — Steam API Retention Funnels & Archetypes
- How achievement funnel proxies (first unlock, completion, %100) were defined and edge cases handled:
- Why `<2h negative review share` is a proxy for refund-zone friction (not true Valve refund rate) and its selection bias:
- Why `k = ?` clusters were chosen (Elbow + Silhouette):

## Session 3 — AAA Sales Calibration & Cyberpunk 2077 Case Study
- Official sales sources used (Capcom Platinum Titles, CDPR IR) and multiplatform vs PC-only caveat:
- Calibration model error (MAPE / R^2) vs naive Boxleiter multiplier:
- What the Cyberpunk 2077 Steam review/playtime curve revealed vs CDPR quarterly financial milestones:

## Session 4 & 5 — Pre-Launch Risk Model, Calibration & Decision Matrix
- Exact chronological Train / Val / Test date boundaries and target prevalence:
- How post-launch leakage was prevented (forbidden columns + strictly past-only studio/publisher history):
- Baseline (Dummy / LogReg) vs LightGBM Test PR-AUC, ROC-AUC, and Brier Score:
- How the publisher cost/payoff matrix determines the optimal threshold `tau*` vs default 0.50:
- Top 3 SHAP features driving pre-launch commercial traction:

## Session 6 — Honest Limitations
- Two strongest statistical limitations (e.g., survivorship/review-rate bias, multiplatform sales confounders) and how I would improve them with Steamworks internal data:
