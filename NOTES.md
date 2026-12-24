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
- **Target:** 500+ reviews at the data snapshot (`reached_hit`). This is a traction proxy, **not sales**. Games with zero reviews stay in as non-hits.
- **Exact chronological Train / Val / Test date boundaries and target prevalence (full calendar years, no random split):**
  - Train 2015-2021: 38,554 games, 12.0% hits. Validation A 2022 (tuning): 9,272, 8.4%. Validation B 2023 (model choice, later calibration and `tau*`): 10,887, 7.7%. Test 2024: 14,655, 6.5%.
  - Games before 2015 only feed studio history. Models are fitted on Train only, with no refit after selection.
  - Session 1 KPIs already included 2024 hit rates, so Test is unmodelled rather than completely unseen.
- **How post-launch leakage was prevented (forbidden columns + strictly past-only studio/publisher history):**
  - The 32 inputs are an allowlist: price, genres, play modes, Mac/Linux, release month and weekday, crowding on the day and in the prior 14 days, and studio history.
  - **Tags are banned for two reasons.** (1) Scrape presence: in 2015-2023 every game with observed reviews has tags and none of the 4,973 potential true zeros does, so having tags gives away the outcome. (2) Tags are added by players, mostly after launch, so popular games collect more of them.
  - Trading Cards and the other store categories, DLC and achievement counts can be added or unlocked after launch. The Early Access flag only marks games still in Early Access today. Crowding in the next 14 days needs competitors' future dates.
  - **Language counts are banned too.** They are today's store values, and a game that sells well may add translations later. I first allowed them, then dropped them after seeing that they were among the strongest inputs. They remain a labelled ablation.
  - Studio history only counts games released at least 365 days earlier. The hit rate is smoothed (5 pseudo-games) and divided by the market rate of the same past period, so a first-time studio scores 1.
  - $100+ prices look like placeholders, so they are replaced by the Train median without a flag.
  - Checks: 200 games recomputed one by one in SQL gave no mismatches; deleting all later games and flipping the last 365 days of outcomes changed no feature; shuffled and coin-flip labels gave no skill (ROC-AUC 0.44 and 0.50).
  - My first shuffled-label check failed: it expected about 0.5 on both sides and got 0.43. A leak would score *above* 0.5, so I made it one-sided and added the coin-flip control. Rare labels seem to cause the downward shift, but I did not prove that.
- **Validation B (2023) results after dropping languages and retuning:**
  - PR-AUC: Dummy 0.077, **logistic regression 0.562** (95% interval 0.523-0.599), LightGBM 0.573 (0.535-0.610). ROC-AUC: 0.900 and 0.899. Brier: 0.073, 0.052 and 0.051.
  - The top 10% of logistic regression scores has a 48% hit rate (6.2x lift) and contains 62% of all hits.
  - **Logistic regression is the chosen model.** The rule, set before the models were compared, was that LightGBM must have a paired PR-AUC gain clearly above 0. With languages it did (0.002 to 0.027); without them it does not (-0.003 to 0.024). The two are close to tied, so the simpler model wins.
  - Removing languages lowered 2023 PR-AUC from 0.593 to 0.562 for logistic regression and from 0.608 to 0.573 for LightGBM. I accept that cost for a more defensible model.
  - Logistic regression over-predicts: its mean is 12.5% against 7.7% observed, because hit rates kept falling after Train. The slope is fine (0.99), so Session 5 mostly needs to correct the level.
- **Ablations on 2023 (logistic regression, change in PR-AUC):** no studio history -0.166, no price -0.041, no crowding -0.002. Untrusted extras: language counts +0.030, Early Access flag 0.000, next-14-day crowding -0.001. Without the history lag the score rises by 0.023; I treat that as possible lookahead and do not use it.
- **Sensitivity:** lift is 5.5x for 250+ reviews, 6.8x for 1,000+ and 5.8x without the potential true zeros.
- **Main drivers (associations):** publisher history and price. Shuffling them costs 0.26 and 0.12 PR-AUC; no other group costs more than 0.023.
- **Where it fails:** ranking is weakest for games under $5 (PR-AUC 0.15, 1.7% hits). The most confident misses are mostly $0.50-3 games from studios with no earlier hits. The most confident false alarms are mostly $20-60 titles from publishers with many earlier hits. Re-listed older games, such as Mass Effect 2 (2010) Edition, also appear as new releases.
- **Limits:**
  - Price, platforms, genres and play modes are still today's store values, not launch-day records. Price matters most: a permanent price cut after a weak launch would flatter the model. Without price, 2023 PR-AUC is 0.522.
  - 2023 has now been used to compare models twice, and the language decision was made after seeing its results, so only Test gives a clean estimate.
  - Prior hits also use today's review counts, so the 365-day lag reduces lookahead but cannot prove it is zero.
  - Older games had longer to reach 500 reviews. All effects are associations, not causes.
- **Test (2024) results, run once with frozen models (14,655 games, 6.5% hits):**

  | Model | PR-AUC (95% interval) | ROC-AUC | Brier | Log loss | Top-10% lift |
  |---|---|---|---|---|---|
  | Dummy | 0.065 (0.060-0.070) | 0.500 | 0.064 | 0.257 | 1.0x |
  | **Logistic regression (headline)** | **0.483** (0.444-0.522) | 0.890 | 0.051 | 0.190 | 6.2x |
  | LightGBM | 0.511 (0.472-0.550) | 0.892 | 0.049 | 0.178 | 6.3x |

  - The top 10% of logistic regression scores has a 40% hit rate and contains 62% of all hits. ROC-AUC (0.900 to 0.890) and lift (6.2x) barely moved from 2023.
  - PR-AUC fell from 0.562 to 0.483. It depends on the hit rate, which also fell (7.7% to 6.5%): PR-AUC is 7.3 times the hit rate in 2023 and 7.4 times in 2024. So the fall mostly fits rarer hits, not clearly worse ranking.
  - LightGBM scored higher on Test (0.511 vs 0.483). Logistic regression stays the headline model, because switching now would mean choosing a model on Test. The intervals overlap; I did not run a paired test on 2024.
  - Over-prediction grew: logistic regression predicts 12.6% on average against 6.5% observed. Its raw probabilities must not be read as real chances before Session 5 calibrates them on 2023, and part of the gap may remain because hit rates fell again in 2024.
- How the publisher cost/payoff matrix determines the optimal threshold `tau*` vs default 0.50:
- Top 3 SHAP features driving pre-launch commercial traction:

## Session 6 — Honest Limitations
- Two strongest statistical limitations (e.g., survivorship/review-rate bias, multiplatform sales confounders) and how I would improve them with Steamworks internal data:
