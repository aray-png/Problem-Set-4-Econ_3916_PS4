# Problem Set 4 — The Model That Fit Too Well

**ECON 3916 · Applied Data Analytics · Topics 12–15**
Role: Analyst, Revenue Forecasting

A departing analyst left behind a store-revenue regression with an in-sample R² of about 0.9 and a note calling it "validated." This problem set rebuilds that model on a simulated panel of 400 stores, works out why the headline number overstates how well it forecasts, and replaces it with a model whose error is measured honestly on stores it has not seen.

**Notebook:** `Econ_3916_PS4.ipynb`

## What's in the notebook

### Phase 1: Reproduce the 0.94
- **1.1 Build the store panel.** Simulates 400 stores with a known data-generating process (seed `20261207`): revenue is concave in floor area (square root), errors grow with store size, five predictors have no true effect, and `trade_area_index` is almost a linear combination of foot traffic and income (VIF ≈ 229).
- **1.2 Fit it the way they did.** OLS on all predictors: in-sample R² 0.905. A 70/30 split gives a train R² of 0.934 and a test R² of 0.833. Over 200 random splits, the test R² ranges from 0.70 to 0.94.
- **1.3 Say what R² is.** Adding three pure-noise columns raises R² slightly and lowers adjusted R², which shows that in-sample R² can never go down when predictors are added.

### Phase 2: Diagnose the failure
- **2.1 Residuals.** Residual plots, Breusch-Pagan, Ramsey RESET, Cook's distance, and classical vs. HC3 standard errors. They show heteroskedasticity (the error bars are wrong), the wrong functional form (the answer itself is wrong), and a few high-leverage large stores.
- **2.2 Over-forecasting by store size.** Errors grouped by floor-area band: small stores are over-forecast (~$93k), mid-large stores are under-forecast, and the largest stores are over-forecast (~$152k in-sample, ~$241k out-of-sample). VIF analysis leads to dropping `trade_area_index`, after which every VIF falls below 4.

### Phase 3: Build something honest
- **3.1 Complexity sweep.** Nine nested models, from floor area alone up to 3-way interactions, scored with 5-fold CV repeated 10 times. Training error keeps falling, while held-out error turns at "+ pairwise interactions" and then rises sharply: the bias-variance trade-off.
- **3.2 Choose and be honest.** Eleven candidates compared with repeated 10-fold CV. The winner's CV RMSE is $109k (95% bootstrap interval $97k–$122k). Nested CV gives a median of $125k, which is the honest estimate of the whole selection process.

### Phase 4: AI expansion (AI authorised)
- **4.1 Learning curve.** The handover model is high-bias (flat curves well above the noise floor), and the flexible model is high-variance. Better features beat more data. Testing on 20,000 freshly simulated stores shows that CV was misled by a single extreme store, and that the best model is **sqrt(floor area) + foot traffic + median income + years open**.
- **4.2 What "validated" meant.** The original cell leaks data: `SelectKBest` sees every store before cross-validation starts. On 300 pure-noise columns, the leaky version reports R² = 0.14, while the honest pipeline reports −0.16.
- **4.3 Handover note.** A plain-English summary for the forecasting team: inputs, expected error on new stores, where the model fails first, and next steps.

## Key takeaways
1. In-sample R² measures fit, not forecasting ability. Judge models on stores they haven't seen.
2. Some problems only distort the error bars (heteroskedasticity), while others make the predictions themselves wrong (a mis-specified functional form).
3. The data used to pick a model can't also be used to score it. Nested CV, or a pipeline that refits every step inside each fold, is required.
4. The right functional form did more for accuracy than extra terms or extra data.

## How to run
Open the notebook in Google Colab and choose **Runtime › Restart and run all**. All randomness is seeded, so the results reproduce exactly.

**Dependencies:** `numpy`, `pandas`, `matplotlib`, `scipy`, `statsmodels`, `scikit-learn`

## AI use
Generative AI was not used in Phases 1–3, as the assignment required. In Phase 4, AI (Claude) was used for Task 4.1 under the P.R.I.M.E. framework, and the full prompt and response are included in the notebook. Task 4.2 was completed without AI.
