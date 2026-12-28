# Pre-registration: 2025 blind test and equal-time outcomes

These rules were written before any prediction for a 2025 game existed and before any 2025 outcome was downloaded
from Steam. Git history is the record: this file and the code are committed first, the predictions second, and the
outcomes are downloaded only after that. They were amended once, on 28 December 2026, before any prediction: see
[Changes](#changes).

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
- An empty or failed answer is never counted as zero. The game is **unresolved** until a count arrives or the rule for
  unavailable games is met.

**Unavailable games.** Steam no longer answers for some games. A game is **unavailable** only if all of this holds:

1. Steam has never returned a count for it.
2. The review service gave an empty answer in at least two separate passes, the first and the last at least 20 hours
   apart.
3. In the last of these passes, the Steam store had no page for it (`appdetails` answers `success: false`).

A pass counts only if a control game, Cyberpunk 2077, still gets a review count and a store page after the empty
answers. Otherwise an outage would look like a list of unavailable games. A failed request is no evidence, and a game
that still has a store page stays unresolved. The store does not say whether a game was removed or is only hidden in the
region of the request, so "unavailable" does not mean "delisted".

Unavailable games are left out of every metric and pass mark. They are neither hits nor flops, and they do not count
towards the limit for unresolved games. The following is published with the result, whatever it shows:

- their number, their share and their list;
- their predicted scores next to those of the scored games: mean, median, 90th percentile, maximum, expected hits, and
  how many are in the top 10% or would have been signed;
- **bounds:** every pass mark computed again over all 18,257 games, with the lowest and highest value it could have had.
  The games left out are taken as all flops, all hits, or hits only inside or only outside the top 10% of scores. The
  unresolved games that remain are treated in the same way.

If more than 1% of the games are unavailable, the bounds are stated next to every claim, and a claim that does not pass
in all four cases is reported as depending on the games left out. The pass marks themselves do not change.

**Pilot, on games released before 2025 only.** It must show that windows filter by the date a review was written, that
split windows add up, that repeated requests agree, that games without reviews can return a true zero, and that every
empty answer belongs to an unavailable game. If any of these fails, this file is amended before any prediction is made.
The pilot applies the rule for unavailable games in two passes seconds apart, without the 20 hours. It only tests
whether empty answers can be explained, and stores none of its answers. The download always needs the 20 hours.

## Procedure

1. Commit this file and the code, then run the pilot. After an amendment, commit it and run the whole pilot again.
2. Make the predictions once, commit them with their hashes, and push.
3. Download 2015-2023 and 2024.
4. Download 2025 from 2 January 2027, when every 2025 game has completed its 365 days. Run each download again at least
   20 hours later, to settle the games without an answer.
5. Score once. If more than 0.5% of games are unresolved, the test is not scored until the download is complete. Any
   that remain are left out and counted, apart from the unavailable ones.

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
- Unresolved and unavailable games are left out within their group and counted apart.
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

### Amendment 1, 28 December 2026: unavailable games

**When.** Before any 2025 prediction was made and before any 2025 outcome was downloaded. The pass marks, the model, the
threshold, the windows and the sample are unchanged.

**Why.** The first pilot failed one of its checks, "games without reviews return a number": 1 of 20 games from 2024 gave
an empty answer. The other checks passed. Its result is in commit `bffbdd9`. The game, app 2624050, stayed empty in seven
requests on the same day, also without a date window, and its store page was gone. Of the other 19 games, seven returned
a true zero, so zeros and empty answers can be told apart.

The rules had no place for such games. They would have stayed unresolved, and more than 91 of them (0.5%) would
have blocked the scoring for good.

**What changed in the rules**

- The category "unavailable", its three conditions, and what is published about these games.
- The pilot check that failed is replaced by two: at least one true zero, and no empty answer without an explanation.
- Each download is run again at least 20 hours later.

**What changed in the code**

- *Resuming.* Games without an answer were asked first after an interruption, and eight empty answers in a row stop a
  run. Once a download had met eight unavailable games, it could not have been resumed. Such games now wait for a second
  pass, where the control game decides whether Steam is still answering.
- *Pace check.* The pilot kept its 200 trial games, so a second run would have sent no requests for them and passed the
  0.5 s pace untested. The pilot no longer reads or writes the outcome database, and the pace passes only after at least
  200 live requests.

**What was seen by then.** The first pilot, and 26 more requests to find the cause, all about games released before 2025.
The first pilot also stored first-year counts of 200 games from 2015-2023, which stay in use: they belong to the fixed sample,
and their windows are unchanged.

**Limits.** The rule was written after seeing a single case, so the share of unavailable games in 2025 is unknown. They
are probably not a random part of the catalog. That is why the bounds are always published.
