# SPEC.md — Steam Digital Goods Market Analytics, Player Retention & Launch Risk Optimization

## Project Objective
Build an end-to-end Business Intelligence and Machine Learning decision-support system for the PC digital games market (Steam), designed to finish cleanly in **6 focused sessions (~2 weeks)**.

The project answers five real commercial questions:
1. **Market & Launch Timing (BI / SQL):** How do pricing, genre saturation, release-window crowding (competitors launching within ±14 days), and Early Access affect commercial traction and sentiment?
2. **Player Retention & Early Frustration Funnels (Steam API + Unsupervised ML):** Using global achievement unlock curves (first achievement -> mid/completion -> 100% rarest) and `<2h playtime` negative review ratios (refund-zone frustration proxy), what distinct behavioral game archetypes exist?
3. **Sales Proxy Calibration (External Ground Truth):** How accurately can public Steam signals (review volume, price, release year, genre) estimate real sales when validated against official publisher disclosures (Capcom Platinum Titles & CD Projekt IR)?
4. **Pre-Launch Commercial Risk & Publisher Decision Optimization (Supervised ML + Decision Theory):** Using **only pre-launch signals** (including strictly past-only studio/publisher track record), can we predict whether a new title crosses a commercial traction threshold—and find the cost-optimal greenlight / marketing-budget threshold via a customizable cost matrix?
5. **AAA Case Study — CD Projekt Red / Cyberpunk 2077:** How closely do Steam daily review volume and `<2h negative review spikes` track CD Projekt S.A.'s official quarterly revenue, refund provisions, and post-patch recovery (Launch Dec 2020 -> Patch 1.5 -> Edgerunners -> 2.0 & Phantom Liberty)?

---

## Core Data Sources
1. **Base Catalog (`data/raw/`):** Public Kaggle Steam Games dataset CSV (downloaded locally by user; profiled via `scripts/profile_data.py` before Session 1).
2. **Public Steam Endpoints (no API key required, fetched in Session 2 with checkpointing):**
   - Achievement percentages: `https://api.steampowered.com/ISteamUserStats/GetGlobalAchievementPercentagesForApp/v2/?gameid={appid}`
   - Reviews & playtime at review: `https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/?input_json={...}` (replaces the retired `store.steampowered.com/appreviews`, which now redirects to the store homepage)
3. **External Ground-Truth Tables (`data/external/`, verified from official IR pages):**
   - `aaa_ground_truth_sales.csv`: Official unit sales disclosed by Capcom (`Platinum Titles`) and CD Projekt S.A. IR reports (plus optional verified PC-primary studio disclosures) mapped to Steam `appid` for sales-proxy calibration.
   - `cdpr_cyberpunk_quarterly.csv`: Official CD Projekt S.A. quarterly/annual milestones & financial figures for the Cyberpunk 2077 case study.

---

## 6-Session Roadmap (Scope-Locked)

> **Architecture Note:** The session boundaries and integrity rules are fixed to keep this inside a 2-week schedule. Within each session, **the architecture, SQL schema, feature set, statistical tests, and visualization choices** are selected based on what is observed in `outputs/data_schema_summary.txt`.

### Session 1 — Catalog Cleaning, SQLite Warehouse & SQL Market KPIs
- **Goal:** Load and clean the raw Kaggle Steam catalog into `data/processed/steam.db` with relational tables (games, genres/tags bridge or normalized structure, developers/publishers), run an automated data-quality audit, and write `sql/market_kpis.sql` covering launch-window crowding, pricing tiers, genre trends, and studio track records.
- **Design Scope:** Specify exact cleaning filters (e.g., excluding free-to-play/DLC/playtests/junk shovelware where appropriate, handling missing dates/prices), SQL schema design, and the compact BI exports to `outputs/app_data/`.

### Session 2 — Bounded Steam API Enrichment (Retention Funnels & Refund-Zone Proxy) + Game Archetypes
- **Goal:**
  1. Write a resumable, rate-limited script to fetch global achievement unlock distributions for a representative cohort (~600–1,000 paid games with achievements) and review-playtime distributions for a focused subset (~200–300 games + Cyberpunk 2077 full timeline sample).
  2. Engineer behavioral retention metrics (e.g., activation rate = max achievement %, completion proxy, rarest achievement %, drop-off slope, `<2h` negative review share).
  3. Cluster games into interpretable behavioral archetypes (evaluate `k` via Elbow + Silhouette) and save figures + summaries.
- **Design Scope:** Specify exact sampling criteria so API runtime stays under ~20–25 minutes, robust retention funnel definitions (handling games with broken/trivial achievements), and clustering pipeline.

### Session 3 — Official Sales Calibration & CDPR / Cyberpunk 2077 Case Study
- **Goal:**
  1. Join `data/external/aaa_ground_truth_sales.csv` with Steam catalog metrics; benchmark naive Boxleiter multipliers against a regularized regression model predicting official unit sales (documenting the PC-vs-multiplatform caveat honestly with cross-validated MAPE / $R^2$).
  2. Align Cyberpunk 2077's Steam review timeline (`<2h` negative ratio, sentiment, daily volume) with `data/external/cdpr_cyberpunk_quarterly.csv` milestones (Launch, Patch 1.5, Edgerunners, 2.0 / Phantom Liberty) to quantify the recovery arc.
- **Design Scope:** Specify the cleanest calibration methodology (log-log regression vs. year/genre-adjusted multiplier), multiplatform caveat handling, and event-study metrics for Cyberpunk 2077.

### Session 4 — Leakage-Free Pre-Launch Risk Model (Chronological Split)
- **Goal:** Predict a clear, defensible commercial traction target (e.g., whether a paid game crosses a meaningful review/revenue-proxy threshold or high-traction + positive-sentiment bar) using **strictly pre-launch features** (price, tags/genres, languages, Early Access flag, release calendar crowding within ±14 days, and strictly past-only developer/publisher historical performance).
- **Requirements:** Chronological Train / Val / Test split; benchmark `DummyClassifier` + `LogisticRegression` vs. `LightGBM`; report **PR-AUC, ROC-AUC, Brier Score, Log Loss** on Validation and Test.
- **Design Scope:** Specify the sharpest, least noisy binary target definition, exact date split cutoffs, past-only studio aggregation with Bayesian smoothing, and feature selection.

### Session 5 — Calibration, Publisher Decision Cost Matrix & SHAP Explainability
- **Goal:**
  1. Evaluate probability calibration (Reliability Curve + Brier Score) and apply calibration on Validation if beneficial.
  2. Frame a **Decision-Theoretic Publisher / Greenlight Cost Matrix** (e.g., funding/marketing cost vs. missed-hit opportunity cost vs. flop loss) and optimize the decision threshold `tau*` on Validation, then report net expected value on Test vs. naive baselines.
  3. Generate SHAP global & local explanations (`TreeExplainer`) and export `test_predictions.csv` + trained pipeline so the Streamlit app can recompute optimal thresholds live.
- **Design Scope:** Specify the cleanest, most economically realistic cost/payoff matrix parameterization so sliders in the dashboard make intuitive sense to both Data Science and Business Informatics reviewers.

### Session 6 — Multi-Page Streamlit App, Cloud Deployment & Portfolio README
- **Goal:** Build `app.py` running strictly from compact artifacts in `outputs/` (< 5 MB total), deploy to Streamlit Community Cloud, and produce an honest, technical English `README.md` with real Test metrics, architecture diagram, limitations, and figures.
- **Required Tabs in `app.py`:**
  1. **Market & Launch Timing BI** (SQL KPIs, genre/price landscape, launch crowding)
  2. **Player Retention Funnels & Game Archetypes** (achievement drop-off curves, `<2h` frustration proxy, cluster profiles)
  3. **AAA Sales Calibration & Cyberpunk 2077 Case Study** (official IR benchmarks + launch-to-recovery timeline)
  4. **Pre-Launch Risk Model, SHAP & Interactive Decision Simulator** (model metrics, live cost sliders, and "score a hypothetical upcoming game" calculator)
