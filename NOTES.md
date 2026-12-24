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
- **Official sales sources used (Capcom Platinum Titles, CDPR IR) and multiplatform vs PC-only caveat:**
  - 29 games: 27 from Capcom's Platinum Titles page (as of 2026-09-30) and 2 from CDPR's H1 2026 report. CDPR figures are floors ("over 65 million").
  - 27 games are multi-platform, so the model predicts official units on **all platforms**, never Steam sales. The 2 PC-only games are kept out of the fit.
  - Reviews were refetched up to each game's `as_of_date`, because catalog counts have mixed dates. The main model counts all purchase types, since official units include keys sold outside Steam.
  - PC units per Steam-purchase review: Cyberpunk at the end of 2020 is 28 (13.7M x 56% PC share), Resident Evil 4 (2005) 48, Dead Rising 3 123. So 30x is plausible for one of three and too low for the others. PC units also include non-Steam copies.
  - Monster Hunter: World uses 30.80M, which includes the Iceborne Master Edition bundle; Capcom's headline is 22.50M.
- **Calibration model error (MAPE / R^2) vs naive Boxleiter multiplier (leave-one-out):**
  - Fixed 30x: MAPE 76.7%, log R^2 -1.81. Refitted median multiplier: 64.2%, 0.46. Ridge on log units: **37.2%** (95% interval 26-51%), **0.85**.
  - Holding out whole franchises gives almost the same ridge result (36.4%, 0.85).
  - Why ridge wins: units grow more slowly than reviews (10% more reviews goes with about 6% more units), so one multiplier undershoots small games and overshoots big ones. Price and release year add almost nothing.
  - Much of the fixed 30x error is expected, because its units include consoles. This is not a fair test of 30x as a Steam multiplier.
  - Sensitivity: ridge MAPE is 38.4% with 22.50M for Monster Hunter: World, 39.8% without the two weak matches (Ultra Street Fighter IV, Monster Hunter Stories) and 40.6% with both changes. The conclusion holds.
  - Limits: 27 games, two publishers, only titles above 1M units. It says nothing about flops and should not be applied to the whole catalog.
- **What the Cyberpunk 2077 Steam review/playtime curve revealed vs CDPR quarterly financial milestones:**
  - Quarterly reviews and CD PROJEKT RED segment revenue move together moderately: Spearman 0.62 on levels (p = 0.043) and 0.69 on quarterly changes (p = 0.091), using 23 full quarters (22 changes). Including 2020Q4 gives 0.67 and 0.73. The circular-shift p-value cannot go much below 0.04 here, so this is weak evidence. Revenue also includes The Witcher.
  - 2020Q4 is shown separately: 22 days of sales, plus pre-orders and launch provisions (PLN 186.1M for expected licensing adjustments, 8.5M for Help Me Refund).
  - Updates brought volume, not an immediate jump in sentiment. Reviews per day rose 2.9x after Patch 1.5 (to 2 March), 5.6x after Patch 1.6 + Edgerunners and 3.9x after 2.0 + Phantom Liberty, while the positive share moved by less than 2 points each time.
  - Sentiment recovered gradually: 81.7% positive in the launch window, 94.9% over the 12 months to November 2026.
  - *March 2022:* the full Patch 1.5 window shows a fall from 82.6% to 66.3% positive, which is misleading. Up to 2 March it was 82.0%; the drop starts on 3 March, the day CDPR halted sales in Russia and Belarus. 77% of the negative reviews from 3 to 14 March are in Simplified Chinese and 11% in Russian, while English stayed at 84% positive. The data shows timing and language, not motive, so do not call it a Russian review bomb.
  - The `<2h` proxy does **not** show the recovery. The first four days are high mechanically (21% of negative and 7% of positive reviews). After that, the negative-minus-positive gap is 2.3 points on days 5-28 and 6.1 points in the last 12 months.

## Session 4 & 5 — Pre-Launch Risk Model, Calibration & Decision Matrix
- Exact chronological Train / Val / Test date boundaries and target prevalence:
- How post-launch leakage was prevented (forbidden columns + strictly past-only studio/publisher history):
- Baseline (Dummy / LogReg) vs LightGBM Test PR-AUC, ROC-AUC, and Brier Score:
- How the publisher cost/payoff matrix determines the optimal threshold `tau*` vs default 0.50:
- Top 3 SHAP features driving pre-launch commercial traction:

## Session 6 — Honest Limitations
- Two strongest statistical limitations (e.g., survivorship/review-rate bias, multiplatform sales confounders) and how I would improve them with Steamworks internal data:
