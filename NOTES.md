# Methodology & Design Notes

The modelling decisions behind this project, with the reasons, results and limits of each.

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
  - *Session 3:* the revenue proxy assumes 30 owners per review (uncalibrated) and uses current, not launch, list price. Both `data/external/` tables started with headers only and were populated with verified figures in Session 3.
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
- **Indie stress test (out of distribution): does the frozen formula work outside Capcom and CDPR? No.**
  - Three indie games, five dated milestones, nothing refitted. The ridge intercept was not saved, so it is rebuilt by arithmetic from the committed tables (-2.7795) and checked against the ridge optimality condition.
  - Ridge prediction against official units on all platforms: Inscryption 9.4M vs 1.46M (**6.5x**, June 2022, when it was sold only on PC), Hollow Knight (2017) 27.1M vs 15M (**1.8x**, August 2025), Stardew Valley 39.5M vs 41M (0.96x, December 2024).
  - Hollow Knight (2017) is the original game, not Silksong. Its 2025 date is a late sales milestone, not a release date.
  - Stardew Valley's small error is not a success: its total includes mobile copies, so errors may be cancelling out.
  - Why it fails: the 27 fitted games have a median of 153 units per review, against 21, 35 and 50 for these three. The refitted multiplier is therefore worse still (7.2x, 4.3x, 3.0x). All three games are inside the fitted range of reviews, price and year, so an input range check would not catch this.
  - I cannot say how much is "indie" and how much is platform mix or the number of copies sold outside Steam. Inscryption had no console sales at all, while every fitted game did.
  - PC units per Steam-purchase review: Inscryption 23, Stardew Valley 37, Hollow Knight (2017) 53. These sit around the assumed 30, but three games do not validate it.
  - Limits: hand-picked successes, so no indie error rate. Figures are rounded or minimums. Both Hollow Knight (2017) figures are developer statements quoted in the press; the 15M coverage does not state the platforms, so I assume all. The 1M PC date is approximate. Devolver's report page blocks automated access, so its Inscryption figure was read from search extracts and trade coverage.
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
- **Calibration (Session 5, 2023 only, cross-fitted in 5 folds with no developer on both sides):**
  - Log loss falls from 0.1905 raw to **0.1726** with a fitted intercept shift (-0.82 log-odds), and Brier from 0.0519 to **0.0480**. The mean prediction moves from 12.5% to 7.7%, which is the actual hit rate.
  - Rule, set before the full comparison but after a quick 2023 preview: keep the one-parameter shift unless another method is clearly better. None is (Platt 0.1727, isotonic 0.1741).
  - The textbook prior shift, which uses only the two hit rates, corrects by just -0.49 and still over-predicts (9.4%). So the level moved by more than the change in hit rate explains.
  - Weak spot: games scored above 70% average 86% predicted but only 78% are hits, so the model is still too confident at the top.
- **How the publisher cost/payoff matrix determines the optimal threshold `tau*` vs default 0.50:**
  - Question: sign a game for a $50k stake, or pass for $0? A signed hit earns **+$99k** and a signed flop loses **-$50k**. A missed hit is the forgone $99k, reported as regret and not subtracted again.
  - With calibrated probabilities, sign when p x gain > (1 - p) x loss. That gives `tau*` = 50 / (50 + 99.4) = **0.335**. Searching for the best threshold on 2023 did not earn clearly more (-$0.03M, 95% interval -1.5 to +1.6), so the break-even value is locked.

    | 2023 policy | Signed | Hit rate | Net payoff proxy (95% interval) |
    |---|---|---|---|
    | **Calibrated, `tau*` = 0.335** | 678 | 59% | **$26.3M** (21.5 to 31.1) |
    | Calibrated, 0.50 | 447 | 69% | $24.0M (19.7 to 28.2) |
    | Raw, 0.50 | 718 | 58% | $26.4M (21.5 to 31.2) |
    | Top 10% of scores | 1,089 | 48% | $23.2M (17.5 to 28.8) |
    | Sign every game | 10,887 | 8% | -$418.7M |

  - `tau*` clearly beats calibrated 0.50 (+$2.3M, interval 0.2 to 4.5) and the top 10% (+$3.1M, 0.4 to 6.1). It does **not** beat raw 0.50 (-$0.1M, -0.9 to +0.8). That is a coincidence: a raw 0.50 equals a calibrated 0.31, close to 0.335. At other ratios raw 0.50 is far off, for example 3,869 against 5,138 stakes of profit at a ratio of 10.
  - Calibration does not find better games, because a shift keeps the ranking. It makes the probability usable in the break-even formula.
- **Payoff assumptions and why the result does not hang on one of them:**
  - **The anchor is uncalibrated.** The median Train hit has a gross proxy of $711k, using 30 owners per review and today's list price. Session 3 found 28, 48 and 123 PC units per review for three games, so 30x is plausible for one and too low for the others. It is not a Steam sales figure.
  - The publisher's 21% is 70% after Valve's cut x 60% after discounts, refunds and tax x a 50% share. The 60%, the 50% and the $50k stake are my assumptions.
  - **Signing a flop assumes $0 recoup.** This is a conservative lower bound on a flop's value: any recoup would make the loss smaller and `tau*` lower.
  - **The 0.5-10 gain-to-loss curve is what makes the framework independent of that single anchor.** `tau*` depends only on the ratio, from 0.67 at 0.5 to 0.09 at 10. With my other assumptions fixed, that range covers about 15 to 110 owners per review. Dollar totals still scale with the anchor, and a user still has to choose a ratio.
  - Across the curve, the threshold set for the right ratio reaches 87-100% of the best payoff possible in hindsight. Keeping 0.335 when the true ratio is different costs more: it reaches 71% at a ratio of 10 and loses money at 0.5.
  - The top 10% rule is slightly better at a ratio of 4, so `tau*` does not win everywhere.
  - **The backtest is not a test on unsigned games.** Publisher history describes the publisher that released the game, which a publisher weighing an unsigned project would not have. In 2024, 814 of the 832 signed games (98%) had a publisher with an earlier hit. Where neither studio had one, the rule signed 10 games and found 7 of 358 hits.
  - Limits: one median payoff for all hits ignores blockbusters and price differences. There is no budget limit on the number of deals, and the model does not say that signing or marketing a game *causes* a hit.
- **Top 3 SHAP features driving pre-launch commercial traction** (logistic regression, 2023, mean |SHAP| in log-odds; associations, not causes):
  - **1. List price (0.64):** higher raises the score. **2. Publisher hit rate against the market (0.39):** higher raises it. **3. Developer's number of prior games (0.26):** more games *lower* it, because prior hits are a separate input; many games with few hits is a bad sign.
  - By group: price 0.64, publisher history 0.41, developer history 0.22. LightGBM agrees on the first two (0.61 and 0.48), then puts genres (0.22) ahead of developer history (0.19).
  - `SPEC.md` planned `TreeExplainer`, but logistic regression won Session 4, so I use exact linear SHAP. TreeExplainer is only used for the LightGBM comparison.
  - Cases, picked by fixed rules. *Signed hits:* Baldur's Gate 3 (98%), Lethal Company (55%), Hogwarts Legacy (91%). *Missed hits:* BattleBit Remastered (6%), DAVE THE DIVER (17%), Brotato (3%), none with a studio hit on record. *False alarms:* Infinity Strash: DRAGON QUEST (98%), Monster Energy Supercross 6 (96%), Fairy Fencer F: Refrain Chord (95%), all from publishers with many prior hits.
  - Lesson: the model rewards track record and price, so it misses breakout debuts and overrates weaker releases from established publishers.
- **2024 decision test, run once with the locked shift (-0.82) and `tau*` = 0.335 (14,655 games, 6.5% hits).** Nothing was refitted. It was not fully blind: Session 4 had already shown the 2024 hit rate and mean raw prediction.

    | 2024 calibration | Brier | Log loss | Mean predicted (actual 6.5%) | Slope |
    |---|---|---|---|---|
    | Raw | 0.0509 | 0.1903 | 12.6% | 0.96 |
    | **Intercept shift** | **0.0444** | **0.1626** | 7.6% | 0.96 |

    | 2024 policy | Signed | Hit rate | Net payoff proxy (95% interval) |
    |---|---|---|---|
    | **Calibrated, `tau*` = 0.335** | 832 | 53% | **$23.8M** (18.6 to 28.7) |
    | Calibrated, 0.50 | 531 | 60% | $21.1M (16.9 to 25.3) |
    | Raw, 0.50 | 912 | 51% | $24.2M (19.0 to 29.3) |
    | Top 10% of scores | 1,466 | 40% | $15.0M (8.6 to 21.6) |
    | Sign every game | 14,655 | 6% | -$590.6M |

  - Calibration carried over: the log-loss gain is 0.028 (interval 0.025 to 0.031). As expected, some over-prediction remains (7.6% against 6.5%), because hit rates fell again after 2023.
  - The top is still too confident: games above 70% average 84% predicted but 69% are hits, a wider gap than in 2023 (86% against 78%).
  - `tau*` clearly beats calibrated 0.50 (+$2.7M, interval 0.2 to 5.2) and the top 10% (+$8.8M, 5.4 to 12.5). Against raw 0.50 there is again no clear difference (-$0.3M, -1.5 to +0.9), as in 2023.
  - The top 10% rule suffers most, because it signs a fixed share of games even when hits get rarer.
  - `tau*` signs 46% of the hits and misses 514 of 952. Its payoff is 97% of the best single threshold in hindsight.
  - Across the 0.5-10 curve, the threshold set for the right ratio reaches 88-99% of hindsight at ratios of 1 or more, but only 70% at 0.75 and 25% at 0.5. When a flop costs more than a hit earns, only the highest scores are signed, and those are the over-confident ones.

## Session 6 — Honest Limitations
- **The two strongest statistical limitations, and how Steamworks internal data would improve them:**
  - **1. Reviews are not sales, and the review rate is not constant.** A hit means 500+ reviews. Units per review differ a lot: 28, 48 and 123 PC units per Steam-purchase review for the three games with a PC figure. A game whose players rarely review can sell well and still count as a non-hit. The dollar payoffs use one assumed value (30) for every game.
    - *Survivorship:* the sources lean towards winners. Official sales exist only for titles above 1M units, the retention sample needs 100+ reviews, and the `<2h` proxy only counts players who wrote a review. Session 4 keeps zero-review games, but it cannot tell a true zero from a missing one with certainty.
    - *Steamworks fix:* net units, gross and net revenue, and refunds per game. I would replace the target with first-year net revenue, estimate the review rate by genre and price instead of assuming 30, and give flops their real recoup instead of $0.
  - **2. Official sales mix platforms.** 27 of the 29 calibration games also sold on consoles, so the ridge model (37.2% MAPE) predicts units on all platforms. Its error mixes the review rate with each game's console share, and I cannot separate the two. The same problem weakens the Cyberpunk comparison: segment revenue covers all platforms and The Witcher.
    - *Steamworks fix:* Steam units by day and region, matched to reviews from the same dates. That removes the console share from the calibration and shows whether an update raised sales or only reviews. Console sales would still need the publisher's own data.
- **Snapshot metadata (the main limit of the pre-launch model):**
  - Price, genres, play modes and platforms are today's store values, not launch-day records. A price cut after a weak launch would flatter the model; without price, 2023 PR-AUC falls from 0.562 to 0.522.
  - Prior hits also use today's review counts. The 365-day lag reduces lookahead but cannot prove it is zero. Older games had longer to reach 500 reviews.
  - *Steamworks fix:* dated price and discount history, sales by date, and wishlists before launch. Dated sales would show exactly what was known on each launch day. Wishlists would add a demand signal that public data lacks, which could help with the breakout debuts the model misses.
- **The `<2h` proxy is not a refund rate.** It depends on who writes reviews and on game length. *Steamworks fix:* actual refunds, with playtime and the reasons players give.
- **What Steamworks would not fix:** a partner sees only its own games. It would give better labels for one publisher's portfolio, not for the whole market, and a small portfolio has few hits to learn from. The honest use is to recalibrate the public model on the portfolio, not to replace it. It would also not make the results causal: the model still could not say whether signing or marketing a game *creates* a hit.

## Market Page Additions — Tags, Same-Genre Crowding and Disclosed AI Use
Written on 28 December 2026, after the 2025 predictions were locked. `src/config.py` is covered by that lock, so the new constants live in `src/market_additions.py` and `src/ai_outcomes.py`.

- **Tags (`sql/market_tags.sql`, 2015-2024, 64,792 tagged games):**
  - A tag is compared only with other tagged games of the same release year. 2025 is left out: 32% of its games have tags, against about 80% or more before.
  - 263 tags have 300+ games after leaving out genre names, generic tags and praise such as "Great Soundtrack". That list was written before any hit share by tag was looked at.
  - **Popular games collect more tags, which flatters most tags.** 163 tags are clearly above 1 among all tagged games. Among the 26,346 games with 20 tags, 81 of these still are and 13 are clearly below 1. The second comparison has its own limit: having 20 tags is itself partly a result of success.
  - Growth is measured from 2021, because games had about 10 tags on average until 2019 and 17 since 2021.
  - Intervals resample developers and are not corrected for 263 comparisons. Tags stay banned from the model.
- **Same-genre crowding:** the most crowded fifth did better in 6 of 9 genres, so there is no consistent penalty. The contrast is weak (364 against 244 rivals in Action), and the Newcombe intervals treat games as independent.
- **Disclosed AI use, supply:** 8% of paid releases in 2024-Q1, 19% in 2025-Q1, 31% in 2026-Q1 and 55% in 2026-Q4. The last quarter is provisional: it lists 11,958 releases, more than twice 2026-Q2, although the data ends on 20 December.
- **Disclosed AI use, 2024 outcomes (exploratory, catalog labels):**
  - Method: the pre-registered logistic regression of the hit on the disclosure and the log-odds of the frozen calibrated score, with developers resampled.
  - Raw: 3.6% of 1,856 disclosing games became hits, against 6.9% of 12,775 others (-3.4 points, interval -4.3 to -2.3).
  - Adjusted: -0.7 points (-1.4 to +0.1), odds ratio 0.78 (0.59 to 1.04). Most of the raw gap goes with things the model already sees, such as price and studio record, and no clear difference remains. With 66 hits, a moderate difference in either direction cannot be ruled out.
  - Added to the pre-registered method, and also fixed before the 2025 scoring: the gap in points, and a comparison within eight fixed score bands (-0.8 points, -1.6 to +0.0).
  - 24 games without a disclosure flag are left out.
- **2025:** `src.ai_outcomes --year 2025` runs once. It refuses to start before the blind test is scored, if this method or the 2024 result was committed after that, or if the 2025 disclosure flags differ from the hash in the code. No outcome is analysed for 2026.
- **Limits:** the flag shows disclosed use only, Valve narrowed the rules in January 2026, and budget and team size are not observed. None of this is causal.

## Hit Share with Equal Time, 2015-2024
Written on 29 December 2026, after the 2015-2023 and 2024 downloads were complete. Code: `src/equal_time_2015_2024.py`.

- **Question:** the lifetime hit share falls from 24.5% (2015) to 6.5% (2024). How much of that is only older games having more years to collect reviews?
- **Method:** a hit is 500+ reviews from one day before release to day 365, all purchase types. The sample (8,516 of 73,368 games), the weights and the estimator are the pre-registered ones: `yearly_share` in `src/equal_time.py`, used unchanged. The lifetime share covers every game, so only the equal-time share has a sampling error.
- **Result:**

  | Release year | Lifetime | First 365 days (95% interval) | Sampled | Unavailable |
  |---|---|---|---|---|
  | 2015 | 24.5% | 9.8% (8.5-11.1) | 510 | 0 |
  | 2016 | 18.3% | 8.3% (7.2-9.4) | 538 | 1 |
  | 2017 | 12.7% | 5.0% (4.4-5.7) | 553 | 0 |
  | 2018 | 10.2% | 4.8% (4.2-5.4) | 584 | 1 |
  | 2019 | 10.7% | 6.7% (6.0-7.3) | 585 | 0 |
  | 2020 | 10.7% | 7.4% (6.7-8.0) | 604 | 1 |
  | 2021 | 9.0% | 6.0% (5.4-6.6) | 649 | 1 |
  | 2022 | 8.4% | 5.8% (5.3-6.4) | 657 | 0 |
  | 2023 | 7.7% | 6.0% (5.5-6.6) | 720 | 2 |
  | 2024 | 6.5% | 5.9% (5.9-5.9) | 3,116 | 11 |

  - The fall is 3.9 points (interval 2.6 to 5.2) instead of 18.0, so 78% of it (71% to 86%) disappears. In relative terms the share fell by 40% instead of 73%.
  - It is not a steady decline: the low is in 2018, 2020 is higher again, and nothing moves clearly since 2021. The result depends on the start year, and 2015 is the highest.
  - First 90 days: 4.8% (3.9-5.8) in 2015 and 4.3% in 2024, no clear fall.
- **The narrow 2024 interval covers sampling error only.** All 2024 games with 100+ catalog reviews are counted. The 599 sampled games below that had no hit, and neither had the 899 in the same groups of 2015-2023. If the sample missed rare hits, 2024 could be up to 6.9%, still below the 2015 interval.
- **Unavailable games:** 17 (0.2% of the sample), left out within their group. Counting all as flops or all as hits moves no year by more than 0.2 points, and the fall stays between 3.7 and 4.0 points. No game is unresolved.
- **The gap between the two measures is not only late reviews:**
  - The 365-day window leaves out Early Access reviews. In 2024 the share by day 365 is 6.5% with them, the same as the lifetime share. For 2015-2023 only the first-365-day count was requested, so that part cannot be separated, and 78% may overstate the effect of extra years.
  - Catalog counts have mixed dates. 32 games of 2024 pass 500 reviews by day 365 but not in the catalog, and 30 of them were released from September on. Their catalog count is probably older than their first year, so the lifetime share of 2024 is slightly too low.
- **Other limits:** equal time is not equal conditions. The number of Steam players and the habit of writing reviews may have changed, and deleted reviews are gone. Nothing here shows a cause.
- **Deviation from the pre-registration:** it plans this table for after the 2025 scoring, because it would reveal the 2025 hit share. It is published earlier here without 2025. No 2025 outcome was downloaded or read, and the locked model, predictions, threshold and pass marks are unchanged. It does show the 2024 hit share under the API labels before the 2025 scoring; the full comparison of 2024 labels still waits. `src.equal_time` runs unchanged after the scoring and adds 2025.
