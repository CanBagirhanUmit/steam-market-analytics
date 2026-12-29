# Steam Market Analytics: Launch Risk, Player Retention and Publisher Decisions

**Live interactive app:** [steam-market-analytics.streamlit.app](https://steam-market-analytics.streamlit.app)

**Can public Steam data tell a publisher which upcoming games are worth signing?** This project goes from 156,468
raw catalog entries to a leakage-audited prediction model, a calibrated signing rule and an interactive Streamlit app.

> Valve does not publish sales or refund rates. Sales, revenue and payoff figures here are **proxies** built from
> public review counts, except where an official company disclosure is cited. A "hit" is a paid game with **500+ reviews**.

## What this actually does

Most paid games on Steam barely get noticed. If you are a publisher deciding which unreleased projects to fund, guessing wrong gets expensive pretty fast. The catch is that all the useful numbers (reviews, player counts, word of mouth) only show up after the game is already out.

This project looks at how far you can get using only what is known before launch day:

1. **Cleaning up the catalog:** The raw Steam export has 156,468 entries, and not all of them are paid games. I loaded them all into a SQLite database and left out free apps, software, playtests, demos, soundtracks, and entries with no name, genre or developer, which leaves 125,039 paid games. I also estimated list prices where a game was on sale, merged different spellings of the same studio, and separated missing review counts from real zeros where the data allowed. That is the baseline for pricing, genres, release timing, and launch crowding.
2. **Checking if players stick around:** Valve doesn't share retention or refund numbers, so I pulled achievement unlock rates for a sample of 800 games to see how far players get. For 300 of them I also counted early negative reviews (from players with two hours or less logged); 235 had enough to use.
3. **Testing sales estimates:** People usually estimate unit sales from review counts. I calibrated that ratio against official AAA sales disclosures, ran a case study on *Cyberpunk 2077*, and then tried the same formula on indie games to see how well it holds up (it doesn't).
4. **Predicting hits without peeking ahead:** It's easy to make a model look strong by accidentally leaking post-launch clues into the features. Here, the model only uses things that could be known before launch: list price, genres, nearby competition, and the studio's earlier releases. One catch is that their values come from today's store data, not from a launch-day record. The ranking model was locked before it was scored on 2024 releases, once.
5. **Turning scores into a yes/no call:** A ranking by itself doesn't tell you where to draw the line. I calibrated the scores into usable probabilities, added a cost-versus-payoff signing rule, and built a Streamlit simulator where you can tweak a hypothetical game and see why the model leans toward **Sign** or **Pass**.

## Key results

All model results are for **2024 releases** (14,655 games, 6.5% hits). The ranking models were frozen, then scored once.
The probability correction and signing threshold were set on 2023 data only, but after I had seen the raw 2024 scores,
including that they ran too high. Those two results are therefore not a fully blind test.

| Question | Result |
|---|---|
| Can hits be ranked before launch? | PR-AUC **0.483** against 0.065 by chance; ROC-AUC 0.890 |
| How useful is the ranking? | The top 10% of scores holds **62%** of all hits, a 6.2x lift |
| Can the probabilities be trusted? | A one-parameter correction cuts log loss from 0.190 to **0.163** |
| Would the signing rule have paid, looking back? | Net payoff proxy **$23.8M** (95% interval 18.6 to 28.7), against -$590.6M for signing every game |

Three results that do not flatter the project:

- **LightGBM scored higher on the test set** (PR-AUC 0.511). It also passed my 2023 selection rule at first. Logistic
  regression won only after I dropped language counts as a leakage risk, a decision made after seeing 2023 results.
  Switching back now would mean choosing a model on the test set.
- **The optimal threshold does not beat a plain 0.50 cut-off on raw scores** ($24.2M, no clear difference). At this
  payoff ratio the two happen to be almost the same rule. They separate at other ratios.
- **The highest scores are too confident.** Games above 70% average 84% predicted, but 69% become hits.

### What the market data shows

- Paid releases rose from 2,182 in 2015 to 14,655 in 2024, while the hit share fell from 24.5% to 6.5%.
- **Most of that fall is only time.** Older games had more years to collect reviews. Counting each game's first 365 days
  alone, the share fell from 9.8% to 5.9%: 3.9 points instead of 18.0. It has been flat at about 6% since 2021. This
  rests on a weighted sample of 8,516 games, 17 of them unavailable. Early Access reviews are not counted, which explains
  part of the gap. 2025 follows after its blind test.
- Launching in a crowded window shows **no consistent penalty**: the most crowded fifth of launches did worse in only
  4 of 10 years.
- Studio record matters: 46.5% of games from developers with two or more earlier hits become hits, against 8.1% for
  first-time developers.

These are associations, not causes.

## The project in five figures

**1. How far players get.** Achievement curves for 775 games split into deeper and shallower progression. The two
groups are ends of a continuous range, not natural types.

![Achievement unlock curves by archetype](outputs/figures/archetype_funnel_curves.png)

**2. Reviews against official sales.** On 27 games disclosed by Capcom and CD PROJEKT, a ridge model cuts the average
error to 37.2%, from 64.2% for a refitted multiplier. The target is units on *all platforms*, consoles included.

![Predicted against official units](outputs/figures/calibration_predicted_vs_official.png)

*Stress test:* the same frozen formula fails on indie games. It predicts 6.5x the official units of *Inscryption* and
1.8x those of *Hollow Knight (2017)*, the original game, not Silksong. The 0.96x for *Stardew Valley* is not proof that
it works, because that total includes mobile copies.

**3. Cyberpunk 2077 from launch to recovery.** Updates brought review volume at once (2.9x to 5.6x more per day), but
approval recovered gradually, from 81.7% positive at launch to 94.9% over the 12 months to November 2026.

![Cyberpunk 2077 review timeline](outputs/figures/cyberpunk_recovery_timeline.png)

**4. Ranking launches before release.** Validation results; on 2023 the two models are close to tied.

![Precision-recall on validation years](outputs/figures/prelaunch_precision_recall.png)

**5. From probability to decision.** With an assumed $50k stake and a $99k gain on a hit, signing pays above a
calibrated probability of **0.335**.

![Payoff by signing threshold](outputs/figures/decision_payoff_threshold.png)

## How leakage was prevented

- **Split by release year, never at random:** train 2015-2021, tune on 2022, choose and calibrate on 2023, test on 2024.
- **An allowlist of 32 inputs.** Reviews, scores, player counts, playtime and achievements are banned.
- **User tags are banned**, because in this dataset games with no reviews have no tags, which gives the outcome away.
- **Language counts are banned**, because successful games may add translations later. This lowered 2023 PR-AUC from
  0.593 to 0.562.
- **Studio history is past-only**, and counts a game only once it is at least 365 days old.
- **The checks are automated:** 200 games recomputed by brute force, all future games deleted, and models trained on
  meaningless labels.
- **Each test step runs once:** first the ranking models, later the calibrated signing rule. The scripts refuse a second run and stop if the frozen files have changed.

## The app

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

| Page | What it covers |
|---|---|
| Market & Retention | Supply, equal-time hit share, prices, genres, player tags, launch timing, disclosed AI use and achievement archetypes |
| Sales Proxy & Cyberpunk | Calibration against official sales, and the Cyberpunk 2077 case |
| Hit Prediction & Leakage | Test metrics, drivers, banned inputs and check results |
| Calibration & Policy | Reliability, signing rules and explained case studies |
| Launch Simulator | Score a hypothetical game and change the deal terms |

The app reads only committed files in `outputs/` (under 5 MB). It needs no raw data, database, SHAP or LightGBM.

**To deploy on Streamlit Community Cloud:** create an app from this repository with `app.py` as the main file and
Python 3.12. The root `requirements.txt` holds only what the app needs.

## Architecture

```mermaid
flowchart LR
    raw[Kaggle Steam catalog] --> db[(SQLite warehouse)]
    api[Steam Web API] --> cache[(API cache)]
    ir[Capcom and CDPR disclosures] --> sales[Sales calibration]
    db --> kpi[SQL market KPIs]
    db --> cohort[Sampled cohort] --> api
    cache --> arch[Retention archetypes]
    cache --> sales
    db --> feat[Past-only features]
    feat --> model[Pre-launch model] --> cal[Calibration and tau*]
    kpi --> out[outputs/]
    arch --> out
    sales --> out
    cal --> out
    out --> app[Streamlit app]
```

```text
app.py                      Navigation only
views/                      One module per page, plus shared loaders and chart style
src/                        Pipeline modules, checks, and the maths shared with the app (decision.py)
sql/                        Market KPI, tag and AI-disclosure queries
data/external/              Official sales and revenue figures, with sources
outputs/app_data/           Compact tables behind the app
outputs/models/             Frozen model, calibrator and settings
outputs/figures/            Figures
NOTES.md                    Every modelling decision and its reasons
```

## Reproducing the pipeline

Put a [Kaggle Steam Games dataset](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) CSV at
`data/raw/games.csv`, install `requirements-pipeline.txt`, then run each module as
`.venv/Scripts/python.exe -m src.<name>`:

| Step | Modules, in order |
|---|---|
| Warehouse and KPIs | `build_warehouse`, `run_kpis` |
| Retention | `select_cohort`, `fetch_steam_api`, `retention_features`, `cluster_archetypes` |
| Sales and Cyberpunk | `fetch_asof_reviews`, `calibrate_sales`, `indie_ood_check`, `cyberpunk_case_study` |
| Pre-launch model | `prelaunch_features`, `train_prelaunch`, `check_prelaunch`, `train_prelaunch --final-test` |
| Decision | `calibrate_decide`, `explain_prelaunch`, `check_decision`, `calibrate_decide --final-test` |
| Equal-time hit share | `fetch_outcomes --pilot`, `--group 2015-2023` and `--group 2024`, then `equal_time_2015_2024` |
| Tags and disclosed AI use | `market_additions`, `ai_outcomes --year 2024` |
| App | `export_app_artifacts`, `check_app` |

- The random seed is 42 and API scripts resume after an interruption.
- A newer catalog file or a fresh API download will give somewhat different numbers, because review counts keep changing.
- The committed test results are locked: `calibrate_decide` and both `--final-test` runs refuse to overwrite them.

## Limitations

- **Reviews are not sales.** The payoff assumes 30 owners per review. Three PC disclosures gave 28, 48 and 123.
- **Deal terms are assumptions:** a $50k stake, a 50% publisher share, 60% of list price kept, and nothing recouped on
  a flop. The simulator lets you change them.
- **Official sales include consoles**, and cover only titles above 1M units from two publishers.
- **The signing result is a look back, not evidence about unsigned games.** The model uses the record of the publisher
  that released each game, which a publisher weighing an unsigned project would not have. Of the 832 games it would have
  signed in 2024, 814 (98%) came from publishers with an earlier hit. Where neither studio had one, it signed 10 games
  and found 7 of 358 hits.
- **The sales formula does not transfer to indie games.** The stress test uses three hand-picked successes, so it shows
  a mismatch, not an indie error rate. On PC alone, *Inscryption*, *Stardew Valley* and *Hollow Knight (2017)* gave 23,
  37 and 53 PC units per review, against the assumed 30.
- **Store data is a snapshot.** Price, genres and play modes are today's values, not launch-day records. Without price,
  2023 PR-AUC falls to 0.522.
- **The model favours track record and price**, so it misses breakout debuts such as BattleBit Remastered and Brotato.
- **The `<2h` negative review share is not a refund rate.** It only covers players who wrote a review.
- **Nothing here is causal.** The model does not say that signing, pricing or marketing a game creates a hit.

[NOTES.md](NOTES.md) covers these in detail, including how Steamworks internal data would address them.
