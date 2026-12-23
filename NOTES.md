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
  - Price tiers (2020-2024): hit share rises from 2.3% under $5 to 49.9% at $30-49.99, then 46.1% at $50-99.99 and 0.4% at $100+. An earlier single $50+ tier showed 27.3%, which was mostly an artifact: 247 games to 2024 sit at exactly $199.99 with zero hits, so $100+ is now a separate tier. The $54.99 group (100 games, 2% hits) also looks odd; it is flagged, not removed.
  - Developer track record (2015-2024): 46.5% hit share with 2+ prior hits vs 8.1% for first-time developers.
- **Limits to watch:**
  - *Session 2:* sample from releases up to 2024-12-31, or fetch fresh review counts. The Early Access flag only marks games still in Early Access.
  - *Session 3 (Cyberpunk):* the `<2h` negative share falls from 39.2% on launch day (2020-12-10) to 3.6% by day five. Part of this is mechanical: on day one few players could have passed 2 hours. Do not read the fall as recovery; compare it with the `<2h` share among positive reviews and with later windows.
  - *Session 3:* the revenue proxy assumes 30 owners per review (uncalibrated) and uses current, not launch, list price. Both `data/external/` tables contain only headers and need verified figures first.
  - *Session 4:* prior games are strictly earlier releases, but their hit status is a snapshot value, not what was known at the target's launch. Tags and list price are snapshot values too. The next-14-day crowding count needs competitors' dates to be known in advance. Treating potential true zeros as non-hits is an assumption: only 0.7% of observed hits lack recommendations, but that is measured on games with reviews.

## Session 2 — Steam API Retention Funnels & Archetypes
- **Data source change:** Valve retired `store.steampowered.com/appreviews` (it redirects to the homepage), so reviews come from `IUserReviewsService/GetAppReviews/v1`. It returns exact counts for date and playtime filters, so no review text or Steam IDs are stored. All 1,601 requests were answered.
- **Cohort:** 800 games from a frame of 12,074 (paid, released by 2024-12-31, not in Early Access, 100+ reviews, 10-500 achievements, under $100). Stratified by price x review tier, balanced by era, with sampling weights. The 100-review floor means results describe games that found an audience, **not flops**.
- **How achievement funnel proxies were defined and edge cases handled:**
  - Activation = highest unlock %; progression depth = median (and lower-quartile) unlock relative to activation; rarest unlock % = an upper bound on 100% completion; decay slope = fall in log unlock % across achievements.
  - The curve is ordered by rarity, not by the order players meet achievements, so it is not a true step-by-step funnel.
  - 775 of 800 games are usable. Excluded: 9 trivial (median unlock >= 80%), 8 broken (highest unlock < 5%), 8 with no API data.
- **Why `<2h negative review share` is a proxy for refund-zone friction (not the Valve refund rate) and its selection bias:**
  - Definition: share of negative first-year Steam-purchase reviews written at 2 hours of playtime or less. The equal 365-day window makes games of different ages comparable. 235 of 300 games have the required 30+ negative reviews.
  - Only players who write reviews are counted, and most refunds leave no review.
  - It strongly follows the same share among positive reviews (rho = 0.75), so much of it probably reflects game length. Always show both: medians are 33% for negative and 11% for positive reviews.
  - Sanity check: 25.6% of sampled negative reviews at 2 hours or less carry Steam's `refunded` flag, against 1.5% of later ones. This supports the proxy but is not a refund rate.
- **Why `k = 2` clusters were chosen (Elbow + Silhouette):**
  - The rule was fixed before seeing the full data: bootstrap ARI >= 0.7 and every cluster >= 5% of games, then the best Silhouette, unless the elbow `k` is within 0.03 of it.
  - `k = 2` wins: Silhouette 0.342, bootstrap ARI 0.89. Deep progression has 351 games (relative median unlock 0.39, rarest 6.1%); shallow progression has 424 (0.13 and 1.0%). Activation is about 73% in both.
  - The separation is modest and Ward clustering agrees poorly (ARI 0.31). PCA shows one continuous cloud, so these are two ends of a **spectrum**, not natural types.
  - *Exploratory alternative, not used:* `k = 4` is the elbow and is stable (ARI 0.82), but its Silhouette (0.279) misses the tolerance. It would separate out a low-activation group (154 games, median highest unlock 34%).
- **Test findings (Holm-corrected associations, not causes; all effects are small to moderate):**
  - Deep-progression games have a higher positive share (median 88% vs 81%, epsilon^2 = 0.064), fewer reviews (585 vs 1,325, 0.024) and lower prices ($14.99 vs $19.99, 0.019).
  - Strategy, Action, Casual, Adventure and Simulation shares differ (Cramer's V 0.15-0.21).
  - The `<2h` negative share does **not** differ detectably between archetypes (34% vs 33%, p = 0.76). At game level it falls only weakly with progression depth (rho = -0.24).
- **Session 4 guardrail:** every metric here is post-launch and listed in `SESSION4_FORBIDDEN_FEATURES` in `src/config.py`.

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
