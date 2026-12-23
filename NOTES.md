# NOTES.md — Technical Decisions & Interview Defense Log

Fill this in your own words after each session so every modeling decision is fresh for Master's interviews.

## Session 1 — Steam Catalog & SQL
- Raw game count vs cleaned paid-game analytical universe (and why F2P/shovelware were filtered):
- Key SQL finding on launch-window crowding (±14 days) or pricing tiers:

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
