# Pre-registration: 2025 blind test and equal-time outcomes

These rules were written before any prediction for a 2025 game existed and before any 2025 outcome was downloaded
from Steam. Git history is the record: this file and the code are committed first, the predictions second, and the
outcomes are downloaded only after that.

**The question:** does the model that was frozen for the 2024 test still rank, calibrate and sign well on games
released in 2025?

## What was already known

- The catalog holds partial 2025 data. Its totals by quarter had been looked at: 1,013 of the 2025 games show 500 or
  more recommendations, and review counts are mostly missing after May 2025.
- Review or recommendation counts of a few well-known 2025 games had been seen, such as Hollow Knight: Silksong and
  Elden Ring Nightreign.
- The share of 2025 games that disclose AI use had been seen by quarter and by genre, without any outcome.
- 2025 features had been built in memory to test the code. No model had scored them.

## What is frozen

Nothing is fitted, tuned or chosen on 2025.

| Item | Value |
|---|---|
| Headline model | Logistic regression from Session 4, trained on 2015-2021 |
| Probability correction | Intercept shift of −0.8198 log-odds, fitted on 2023 |
| Signing threshold | tau* = 0.3348 |
| Payoff | +$99,361 for a signed hit, -$50,000 for a signed flop (proxies) |
| Model file, SHA-256 | `c5fe2c088ac93486980c2c9c9b7162785c74e1c18b096048f8f2970cae76f0be` |
| Feature file 2015-2024, SHA-256 | `eb4bc78d19667a6f63328c626823e10ea830adc9515050afc5ef40a99bdd5ea0` |

LightGBM is scored as well and its paired difference is reported. It cannot replace the headline model, whatever the
result.

## Games and inputs

- All 18,257 paid games released in 2025 according to the frozen catalog. None is sampled or left out.
- The same 32 inputs, built by the same code. The build must reproduce every 2015-2024 row exactly.
- Outcomes after 2024 are blanked before the build. Studio history counts only games released at least 365 days
  earlier, so it ends in 2024.
- The predictions file stores no outcome, only scores.

## Outcomes

Counts come from Steam's `GetAppReviews`, for all languages and including periods that Steam marks as off-topic. Dates
are UTC, and every window has a fixed end. D is the release date in the catalog.

| Outcome | Reviews counted | Use |
|---|---|---|
| **Total by day 365 (primary)** | All reviews before D + 365 days, all purchase types | Blind test |
| Total by day 365, Steam purchases | The same, copies bought on Steam only | Alternative label |
| First 365 days | From D − 1 day to D + 365 days, all purchase types | Hit share by year |
| First 90 days | From D − 1 day to D + 90 days, all purchase types | Hit share by year |

- A **hit** has 500 or more reviews.
- The primary outcome includes Early Access reviews, because the counts behind the model's original label do too.
- Windows start one day early because Steam gives no hour or time zone for a release.
- A shorter or narrower window is requested only if the wider one reaches 500 reviews. It cannot hold more reviews
  than the wider one, so this changes no hit label.
- An empty or failed answer is **unresolved**. It is never counted as zero.

**Pilot, on games released before 2025 only.** It must show that windows filter by the date a review was written, that
split windows add up, that repeated requests agree and that games without reviews return a number. If any of these
fails, this file is amended before any prediction is made.

## Procedure

1. Commit this file and the code, then run the pilot.
2. Make the predictions once, commit them with their hashes, and push.
3. Download 2015-2023 and 2024.
4. Download 2025 from 2 January 2027, when every 2025 game has completed its 365 days.
5. Score once. If more than 0.5% of games are unresolved, the test is not scored until the download is complete. Any
   that remain are left out and counted.

The scripts refuse to go on if a rule file, the code or the predictions are uncommitted, if a locked hash differs, if an
outcome is older than the committed predictions, or if results already exist.

## Pass marks

Computed on the primary outcome with the headline model. 95% intervals come from 1,000 bootstrap draws of whole
developers.

| Claim | Passes if | 2024, for reference |
|---|---|---|
| Ranking | Lift of the top 10% of scores is at least 5 | 6.2 |
| Calibration | Mean prediction divided by the actual hit rate is between 0.8 and 1.25 | 1.17 |
| Signing | The interval of the net payoff at tau* lies above $0 | $18.6M to $28.7M |
| Signing | The interval of its advantage over signing the top 10% lies above $0 | $5.4M to $12.5M |

Signing passes only if both rows pass. The claims are judged separately, and **all of them are published, passed or
not.** The model is not refitted or recalibrated to improve the result.

Also reported, without a pass mark: PR-AUC, ROC-AUC, Brier score and log loss; every signing rule from the 2024 test; the
payoff at other gain-to-loss ratios; the alternative labels, plus thresholds of 250 and 1,000 reviews; and games where
neither studio has an earlier hit.

**Reading a calibration failure.** The model's original label came from catalog counts, and this one comes from Steam's
API. The 2024 games are therefore labelled both ways, and that comparison is published next to the result. It may help to
explain a failure but cannot turn it into a pass.

## Hit share by year, with equal time

- **2025** is complete.
- **2024** is complete for games with 100 or more reviews or recommendations in the catalog. Of the rest, 400 games with
  1-99 and 200 with none are sampled.
- **2015-2023** are sampled: 400 games per year with 200 or more, 100 per year with 100-199, and over all nine years 600
  with 1-99 and 300 with none.
- The sample is fixed in advance: 8,516 games, SHA-256
  `4d7be86b9df9e61f8edcb72d3fbc38dffd3cbb21d5e2a8e213a064b50d3af45f`.
- Shares are weighted back to every paid game of the year. For 2015-2023 the two lowest groups share one rate across
  years. An extra upper bound shows how high the share could be if the sample missed rare hits there.
- It is calculated after the blind test is scored, because it reveals the 2025 hit share.

Equal windows fix exposure time only. Deleted reviews cannot be counted, and players' habit of writing reviews may have
changed. A remaining trend is not proof of a cause.

## Secondary analysis: disclosed AI use

- **Question:** do games that disclose AI use become hits less or more often than games the model scored alike?
- **Method:** a logistic regression of the hit on the disclosure flag and the log-odds of the frozen calibrated score,
  with intervals from resampling developers. The raw hit shares are shown next to it.
- **Order:** the code is written and run on 2024 (catalog labels, exploratory) and committed before the 2025 blind test
  is scored. It is then run unchanged on 2025 with the primary outcome.
- **Wording:** an association with *disclosed* AI use. Games that do not disclose may still use AI, and budget and team
  size are not observed. No outcome is analysed for 2026.

## Changes

Any change after the first commit is listed here with its date and reason. After the predictions are committed, this
file is locked by its hash; later deviations go in `NOTES.md` and next to the results.
