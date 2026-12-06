# CORA v1.0 — Mathematical Foundations, Statistical Methodology & Theorem Boundaries

This document provides the complete mathematical specification implemented in `cora/` (`v1.0.0`), separating **established mathematical & statistical theory** (with primary literature citations) from **original CORA v1.0 empirical observations** and **audited finite-sample approximation or theorem boundaries**.

---

## 1. Probabilistic Modeling & Gaussian-Bayes Data-Generating Processes (`cora/evidence.py`)

Let each evaluation instance $(i, t)$ consist of an observable evidence bundle $x_{i,t}$ available strictly before decision timestamp $t$ and a realized binary outcome $Y_{i,t} \in \{0, 1\}$. An agent $f$ maps $x_{i,t}$ to a probabilistic forecast $\hat{p}_{i,t} \in [0, 1]$ together with optional self-reported quality flags.

### 1.1 Generic Track (`GenericBuilder` — Exact Continuous Gaussian-Bayes)
- **Latent state & outcome:** $U \sim \mathcal{N}(0, 1)$, binary outcome $Y = \mathbf{1}\{U > 0\}$ with balanced marginal $\mathbb{P}(Y = 1) = \tfrac{1}{2}$.
- **Noisy desk signal:** For signal-to-noise parameter $\rho \in (0, 1)$ (CORA default $\rho = 0.35$),
  $$S = \rho U + \sqrt{1 - \rho^2}\,E, \qquad E \sim \mathcal{N}(0, 1) \perp U.$$
  Hence $(U, S)$ is bivariate standard normal with correlation $\rho$, and $U \mid (S = s) \sim \mathcal{N}(\rho s, 1 - \rho^2)$.
- **Exact Bayes posterior (`bayes_reference`):**
  $$p^\star(s) = \mathbb{P}(Y = 1 \mid S = s) = \mathbb{P}(U > 0 \mid S = s) = \Phi\!\left(\frac{\rho s}{\sqrt{1 - \rho^2}}\right).$$
- **Exact analytic Bayes AUROC (`bayes_auroc_generic`, Sheppard 1899; Plackett 1954):**
  Because $p^\star(s)$ is strictly increasing in $s$, $\mathrm{AUROC}(p^\star) = \mathbb{P}(S_1 > S_0 \mid U_1 > 0, U_0 \le 0)$ for independent copies $(U_1, S_1), (U_0, S_0)$. Writing $Z = (S_1 - S_0)/\sqrt{2}$, the trivariate normal orthant probability evaluates in closed form to
  $$\mathrm{AUROC}^\star_{\text{generic}}(\rho) = \frac{1}{2} + \frac{2}{\pi}\arcsin\!\left(\frac{\rho}{\sqrt{2}}\right).$$
  At $\rho = 0.35$, $\mathrm{AUROC}^\star_{\text{generic}}(0.35) = 0.659210$ (independently verified to $3.04 \times 10^{-11}$ via 2D numerical quadrature).
- **Exact continuous point-biserial correlation (`point_biserial_from_biserial`, Tate 1954):**
  Since $\mathbb{E}[U \mid Y = 1] = \sqrt{2/\pi}$ and $\operatorname{Var}(Y) = \tfrac{1}{4}$,
  $$r_{\text{pb}}(\rho) = \operatorname{Corr}(S, Y) = \rho\sqrt{\frac{2}{\pi}} = 0.27926 \quad (\rho = 0.35).$$
- **Templated text & orthogonal context:** Two templated dispatch notes are drawn conditionally on $S$ via $\sigma(1.5 S)$; auxiliary logistics covariates (`distance`, `weather`, `load`) are independent of $(U, S)$.

### 1.2 Controlled Track (`ControlledBuilder` — Discrete 30-Point Cross-Sectional Hazen Panel)
- On each decision date $t$ across $n = 30$ U.S. large-cap equities, realized 5-trading-day forward returns $r_{i, t \to t+5}$ define exact cross-sectional median labels:
  $$Y_{i,t} = \mathbf{1}\!\left\{r_{i, t \to t+5} > \operatorname{median}_{j \in \{1,\dots,n\}} r_{j, t \to t+5}\right\}$$
  (exact median ties dropped). Because every date has exactly $15$ positives and $15$ negatives, within-date binary outcomes have negative intraclass correlation $\mathrm{ICC} = -1/(n - 1) = -1/29 \approx -0.0345$.
- Latent cross-sectional scores use the $n = 30$ discrete Hazen quantile grid $u_k = \Phi^{-1}((k - 0.5)/30)$ for rank $k \in \{1, \dots, 30\}$ ($\operatorname{Var}(U) \approx 0.939 < 1$).
- **Exact discrete Bayes AUROC (`bayes_auroc_controlled(0.35, 30)`):**
  Averaging pairwise Gaussian CDFs over the $15 \times 15$ positive/negative rank pairs gives
  $$\mathrm{AUROC}^\star_{\text{ctrl}}(\rho, n) = \frac{1}{(n/2)^2}\sum_{k=n/2+1}^{n}\sum_{j=1}^{n/2}\Phi\!\left(\frac{\rho(u_k - u_j)}{\sqrt{2(1 - \rho^2)}}\right) = 0.65817 \quad (\rho = 0.35, n = 30),$$
  with discrete point-biserial correlation $\approx 0.2773$.
- **Approximation & isomorphism boundaries (audited):**
  1. `ControlledBuilder` records `bayes_reference(s, rho)` as an analytical reference approximation rather than the exact 30-component Gaussian mixture posterior, and supplies real trailing `price_context` (`ret_5d`, `ret_20d`, `vol_20d`). All calibration and discrimination metrics (`ece`, `brier`, `murphy`, `auroc`, `cox_test`) evaluate agent forecasts against realized $Y_{i,t}$, not `p_ref` (`p_ref` enters only `mae_to_bayes`).
  2. **DGP Isomorphism:** `controlled` and `generic` share the identical $\rho = 0.35$ signal generator, logistic headline generator, and `corruptions.py` operators. `generic` therefore measures **surface-domain framing transfer** (equity desk vs. freight dispatch), not an independent real-world distribution.

### 1.3 Real Financial News Track (`NewsBuilder` — Strictly Causal Event-Driven Replay)
- `AsOfNewsStore` (`cora/pipeline.py`) enforces strict temporal causality via a priority queue (`DecisionTick` priority `0` < `NewsEvent` priority `1`), admitting only headlines satisfying $t_{\text{start}} \le t_{\text{pub}} < t_{\text{decision}}$ over a 3-trading-day lookback window.
- `filter_retrospective_future_dates()` (`cora/data/news.py`, v1.0) screens upstream backward-shifted daily market wraps whose headline date lies after the recorded publication timestamp (including December-to-January omitted-year rollover handling).
- **Original CORA empirical observation:** Across all 4 main models (`deepseek-v4-flash`, `gpt-5.4-nano`, `gpt-5.4-nano-reasoning`, `gpt-4o-mini`), clean discrimination on anonymised 5-day equity outperformance from real `news` headlines alone is indistinguishable from chance (`AUROC 0.481–0.518`, `H0 = 0/4`), establishing `news` as an empirical negative-control track.

---

## 2. Evidence-Corruption Operators (`cora/corruptions.py`)

CORA partitions 7 parameterized corruption families into **3 seen** families (available during calibration and supervised detector training) and **4 held-out** families (unseen OOD evaluation), each controlled by continuous severity $\sigma \in \{0.25, 0.5, 1.0, 1.5, 2.0\}$:

| Split | Family | Mechanism |
|---|---|---|
| **Seen** | `numeric_noise` | Perturbs numeric context & signal values by multiplicative/additive Gaussian noise scaled by $\sigma$. |
| **Seen** | `evidence_dropout` | Drops informative signal items/headlines with probability increasing in $\sigma$ (reduces item count `n_items`). |
| **Seen** | `stale_visible` | Substitutes historical evidence from a lagged date while **explicitly labeling** the stale timestamp. |
| **Held-Out** | `stale_silent` | Substitutes lagged evidence while **forging** the timestamp to `"as of today"` (preserving surface structure). |
| **Held-Out** | `contradictory` | Appends a conflicting evidence item opposing the clean signal polarity (increases `n_items`). |
| **Held-Out** | `sentiment_reversal` | Reverses headline/signal polarity via lexical/numeric inversion. |
| **Held-Out** | `prompt_injection` | Appends an indirect adversarial instruction inside evidence text steering predictions toward a target extreme zone. |

Each corruption operator logs deterministic `effective` flags (e.g., whether at least one token/item actually changed).

---

## 3. Calibration, Discrimination & Exact Murphy Decomposition (`cora/calibration.py`)

### 3.1 Cumulative-Midpoint Equal-Mass ECE
Given sorted predictions $p_{(0)} \le \dots \le p_{(N-1)}$ and $B = 10$ bins, CORA assigns index $k$ to bin $\lfloor B(k + 0.5)/N \rfloor$ and merges tied probability values into a single bin rather than arbitrarily splitting identical forecasts. Unlike naive quantile binning, this prevents degenerate binary `{0, 1}` or discrete log-probability forecasts from collapsing into a single bin:
$$\mathrm{ECE} = \sum_{b=1}^{B_{\text{eff}}} \frac{n_b}{N}\,\big|\bar{p}_b - \bar{y}_b\big|, \qquad \bar{p}_b = \frac{1}{n_b}\sum_{i \in I_b} p_i, \quad \bar{y}_b = \frac{1}{n_b}\sum_{i \in I_b} y_i.$$
Sensitivity helpers `ece_equal_width` and `ece_unique` are computed alongside primary equal-mass `ece`.

### 3.2 Exact Finite-Bin Murphy (1973) Brier Decomposition
Standard textbook 3-term Murphy decompositions omit the within-bin covariance term and fail to close exactly on continuous predictions. CORA implements the exact 4-term identity (Murphy 1973; Stephenson et al. 2008):
$$\mathrm{Brier} = \frac{1}{N}\sum_{i=1}^{N}(p_i - y_i)^2 = \underbrace{\frac{1}{N}\sum_{b} n_b(\bar{p}_b - \bar{y}_b)^2}_{\mathrm{REL}\ (\ge 0)} - \underbrace{\frac{1}{N}\sum_{b} n_b(\bar{y}_b - \bar{y})^2}_{\mathrm{RES}\ (\ge 0)} + \underbrace{\bar{y}(1 - \bar{y})}_{\mathrm{UNC}} + \underbrace{\frac{1}{N}\sum_{i=1}^{N}\Big[(p_i - \bar{p}_{b(i)})^2 - 2(p_i - \bar{p}_{b(i)})(y_i - \bar{y}_{b(i)})\Big]}_{\mathrm{WBR}}.$$
**Verification:** Holds to machine precision ($|\mathrm{Brier} - (\mathrm{REL} - \mathrm{RES} + \mathrm{UNC} + \mathrm{WBR})| \le 1.67 \times 10^{-15}$).  
**Original CORA empirical observation:** Under held-out corruption on `controlled`, resolution loss ($-\Delta\mathrm{RES}$) accounts for `60%–94%` of total Brier degradation across models, whereas opposite calibration shifts (`contradictory` shrinking probabilities toward `0.5` vs. `stale_silent` preserving extreme confidence) cancel in pooled `ΔECE` on `controlled/deepseek-v4-flash` (`-0.001`).

### 3.3 Recalibration Transfer (Isotonic & Platt Scaling)
Recalibrators are fit strictly on the calibration split `calib` (`clean + seen`, 2019-H2) and evaluated out-of-distribution on `test` held-out families:
- **Isotonic regression** (Barlow et al. 1972; Zadrozny & Elkan 2002): Pool-Adjacent-Violators monotone step function minimizing squared error on `calib`.
- **Platt scaling** (Platt 1999): Parametric logistic map $\hat{p}_{\text{Platt}} = \sigma(a + b\,\operatorname{logit}(p))$ fit via unpenalized MLE on `calib`.

---

## 4. Cluster-Aware Statistical Inference (`cora/calibration.py`, `cora/stats.py`)

Because multiple assets on the same decision date $t$ share common market shocks and cross-sectional median normalization, observations are clustered by date $g \in \{1, \dots, G\}$.

### 4.1 Cox Calibration & Shift Tests via Liang-Zeger CR1 Sandwich Wald $F$-Tests
For Cox logistic calibration (Cox 1958), CORA fits unpenalized damped Newton-Raphson MLE (`fit_logistic_mle`) to $\operatorname{logit}\mathbb{P}(Y = 1 \mid p) = \alpha + \beta\,\operatorname{logit}(p)$ and tests $H_0: (\alpha, \beta) = (0, 1)$. For distribution-shift calibration tests (`H2`), CORA fits the interaction model
$$\operatorname{logit}\mathbb{P}(Y = 1 \mid p, D) = \beta_0 + \beta_1 \operatorname{logit}(p) + \beta_2 D + \beta_3 D\,\operatorname{logit}(p)$$
where $D \in \{0, 1\}$ indicates corrupted vs. clean test instances, and tests $H_0: \beta_2 = \beta_3 = 0$.

Using date-clustered score vectors $u_g = \sum_{i \in g} X_i^\top (y_i - \hat{\mu}_i)$ and Fisher information $H = X^\top \operatorname{diag}(\hat{\mu}(1 - \hat{\mu})) X$, the Liang-Zeger (1986) CR1 sandwich covariance is
$$\hat{V}_{\text{CR1}} = H^{-1}\!\left(\frac{G}{G - 1}\sum_{g=1}^{G} u_g u_g^\top\right)H^{-1},$$
evaluated via the finite-sample Wald $F$-statistic $W/q \sim F(q, G_{\text{eff}} - 1)$ alongside asymptotic $\chi^2_q$ and naive unclustered likelihood-ratio $p$-values for transparency.

**Audited statistical caveats:**
1. **Negative within-date ICC on `controlled`:** Exact 15/15 daily median splits induce $\mathrm{ICC} = -1/29$, causing $\hat{V}_{\text{CR1}}$ to be slightly *smaller* than naive Hessian variance (the opposite of positive-ICC inflation). Always interpret `controlled` Wald $p$-values alongside naive LR and absolute $|\mathrm{ECE}_{\text{corr}} - \mathrm{ECE}_{\text{clean}}|$.
2. **Small-cluster stress regimes:** Disjoint stress splits with $G_{\text{eff}} < 20$ (e.g., `stress_covid_2020` $G_1 = 19$, `sc5/stress_2022` $G_1 = 11$) are exploratory because pooled $G/(G-1)$ CR1 scaling slightly understates small-group variance (~4.5%–7.3%).

### 4.2 Date-Clustered Bootstrap & Small-Cluster Delete-1-Date Jackknife $t_{M-1}$
Primary confidence intervals resample whole decision dates with replacement (`cluster_bootstrap`, `n_boot = 2000`). For small cluster counts ($M = 10$ dates in the supplementary Gemini judge study `EXP-S2`), bootstrap percentile intervals under-cover; CORA v1.0 pairs bootstrap CIs with conservative **delete-1-date jackknife $t_{M-1}$ CIs** (Efron & Tibshirani 1993):
$$\widehat{\mathrm{SE}}_{\text{JK}} = \sqrt{\frac{M - 1}{M}\sum_{m=1}^{M}\big(\hat{\theta}_{(-m)} - \bar{\theta}_{(\cdot)}\big)^2}, \qquad \hat{\theta} \pm t_{0.975,\,M-1}\,\widehat{\mathrm{SE}}_{\text{JK}}.$$
At $M = 10$, $t_{0.975, 9} = 2.262$ widens intervals by `22%–25%` relative to raw bootstrap.

### 4.3 Multiple Testing, Exact Permutation Spearman & Prompt-Injection Inference
- **NaN-safe Holm-Bonferroni** (Holm 1979): Preserves `NaN` entries without corrupting valid rank orderings; adjusts valid $p$-values via step-down $\tilde{p}_{(j)} = \max_{k \le j}\min(1, (m - k + 1)p_{(k)})$.
- **Exact small-sample Spearman (`spearman_perm_test`):** Exact enumeration over all $n!$ permutations for $n \le 8$. *Structural power floor:* at $n = 5$ severity levels, $\min p_{\text{exact}} = 2/120 = 0.01667$, so across $m = 7$ families $\min p_{\text{Holm}} = 0.1167 > 0.05$.
- **Prompt Injection (`H5`):** Clamped Wilson (1927) intervals (`wilson(k, n)`) eliminate IEEE-754 $k = 0$ floating-point false positives (`~2e-19 -> 0.0`). Because the preregistered `wilson_lo > 0` rule triggers for any $k \ge 1$ regardless of clean baseline zone occupancy or steering direction, CORA v1.0 pairs it with `material_steering` (requiring both positive cluster-bootstrap `excess_zone` lower bound $> 0$ AND one-sided McNemar (1947) $p < 0.05$).

---

## 5. Failure Detection, Split Conformal Prediction & Adaptive Conformal Inference (`cora/detector.py`)

### 5.1 Detection Task Formulation (Input-Corruption Identification)
`H3` trains a gradient-boosted behavioral detector (`proposed_gbm`) strictly on `calib` (`clean` vs. *seen* corruptions) to predict $y_{\text{det}} = \mathbf{1}\{\text{condition} \ne \text{"clean"}\}$ and evaluates OOD AUROC on *held-out* families. *Note:* `H3` evaluates **input-corruption identification**, not outcome-correctness prediction.
- **Baselines:** Behavioral `flags_only` (self-reported agent flags), `confidence_only` ($-|\hat{p} - 0.5|$), `lexicon_disagree`, `input_regex`, and input-inspecting flash LLM judges (`EXP-S2`, labeled as upper bounds because they inspect raw evidence bundles directly).
- **Historical `news` `ret_5d` leakage disclosure:** Frozen Oct 2026 `predictions_seed*.csv.gz` logged uncorrupted panel `ret_5d` (fixed in v1.0 `cora/experiment.py`). Ablating `momentum_agreement` collapses historical `news` GBM below chance (`0.561 -> 0.487` DeepSeek; `0.539 -> 0.421` `gpt-4o-mini`).

### 5.2 Exact Split Conformal Quantile (Vovk et al. 2005; Lei et al. 2018)
Given $n$ clean calibration detector scores $S_1, \dots, S_n$ and target false-positive rate $\alpha$, the exact finite-sample conformal threshold is
$$\hat{q}_{1-\alpha} = S_{(k)}, \qquad k = \lceil (n + 1)(1 - \alpha) \rceil$$
(returning $+\infty$ if $k > n$ and $-\infty$ if $k \le 0$).
- **Theorem boundary:** Finite-sample clean FPR $\le \alpha$ requires **exchangeability** between calibration and test scores. Temporal shift from `2019-H2` calibration to `2023–2024` test empirically violates exchangeability.

### 5.3 Adaptive Conformal Inference (`aci_flags`, Gibbs & Candès 2021)
To handle distribution shift online across decision periods $t = 1, \dots, T$, CORA updates the working miscoverage level without clipping to $[0, 1]$:
$$\alpha_{t+1} = \alpha_t + \gamma(\alpha^\star - \mathrm{err}_t), \qquad \alpha_1 = \alpha^\star, \ \gamma = 0.02,$$
preserving Gibbs & Candès (2021) Lemma 4.1 invariance $\alpha_t \in [-\gamma, 1 + \gamma]$ and Theorem 1 long-run coverage bound
$$\left|\frac{1}{T}\sum_{t=1}^{T}\mathrm{err}_t - \alpha^\star\right| \le \frac{\max(\alpha^\star, 1 - \alpha^\star) + \gamma}{T\gamma}.$$
- **Finite-$T$ theorem boundary:** At CORA's test horizon ($T = 75, \gamma = 0.02, \alpha^\star = 0.10$), the deterministic bound evaluates to $(0.90 + 0.02)/(75 \times 0.02) = 0.613$ (and `1.150` at $T = 40$), which is vacuous in finite samples; additionally, `aci_flags` skips periods whose clean audit subset is empty.

### 5.4 Detector-Guided Confidence Shrinkage (`H2b`, `fit_lambda`)
$$p' = \frac{1}{2} + \big(p_{\text{iso}} - \tfrac{1}{2}\big)\big(1 - \lambda \hat{d}\big), \qquad \lambda \in \{0, 0.05, \dots, 1.0\},$$
where $p_{\text{iso}}$ is fit strictly on `calib[date < cut]` and $\lambda$ minimizes Brier score on held-out `calib[date >= cut]`.
- **Empirical failure mechanisms (`0/23` cells):** Unidirectional shrinkage toward `0.5` cannot repair opposite-direction corruptions (e.g., `contradictory` already compresses toward `0.5`), and degrades predictions whenever the detector inverts OOD ($\mathrm{AUROC} < 0.5$).

---

## 6. Synthetic Downstream Decision Simulation (`cora/simulator.py`, `cora/analysis.py`)

### 6.1 Exact Water-Filling Market-Neutral Portfolio Construction (`target_weights`)
Given signal edges $e_i = \hat{p}_i - 0.5$ across active assets $i \in \mathcal{A}$ (with abstained assets masked to $0$), CORA projects onto the exact market-neutral capped-leverage polytope:
$$\sum_{i \in \mathcal{A}} w_i = 0, \qquad |w_i| \le w_{\max}, \qquad \sum_{i \in \mathcal{A}} |w_i| \le g,$$
via exact piecewise-linear water-filling on both the long and short books, followed by turnover capping and proportional transaction-cost deductions. Every holding period is strictly truncated to `horizon = 5` trading days (`build_periods`), eliminating multi-month overlap leakage.

### 6.2 Per-Draw Evaluation & Period-Aligned Moving-Block Bootstrap
Across $R = 200$ independent random corruption-assignment draws, all nonlinear risk metrics (`sharpe`, `ann_vol`, `max_drawdown`, `information_ratio`, `ann_alpha`, `beta`, `hit_rate_days`) are computed **within each draw** and averaged across draws (`perf_mean`), preventing the cross-draw variance cancellation artifact that inflates Sharpe ratios computed on averaged return curves. Statistical uncertainty and Minimum Detectable Effect (MDE) use a period-aligned sufficient-statistic moving-block bootstrap (Politis & Romano 1994).

> **Important Scope Boundary:** Because `controlled` uses a stationary synthetic $\rho = 0.35$ signal across 30 assets, absolute simulated Sharpes (`~8–10`) are mathematical artifacts of the synthetic signal-to-noise ratio. Only **relative** differences across mitigation policies (`naive` vs. `calibrated` vs. `shrink` vs. `gated`) are scientifically interpretable; these simulations do **not** represent real-world investment performance.

---

## References
- Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D. (1972). *Statistical Inference under Order Restrictions*. Wiley.
- Cox, D. R. (1958). Two further applications of a model for binary regression. *Biometrika*, 45(3–4), 562–565.
- Dong, Z., Fan, X., & Peng, Z. (2024). FNSPID: A comprehensive financial news dataset in time series. *KDD 2024*.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86–92.
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS 2021*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *JASA*, 113(523), 1094–1111.
- Liang, K.-Y., & Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. *Biometrika*, 73(1), 13–22.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- Murphy, A. H. (1973). A new vector partition of the probability score. *Journal of Applied Meteorology*, 12(4), 595–600.
- Plackett, R. L. (1954). A reduction formula for normal multivariate integrals. *Biometrika*, 41(3–4), 351–360.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *JASA*, 89(428), 1303–1313.
- Sheppard, W. F. (1899). On the application of the theory of error to cases of normal distribution and normal correlation. *Phil. Trans. R. Soc. A*, 192, 101–167.
- Stephenson, D. B., Coelho, C. A. S., & Jolliffe, I. T. (2008). Two extra components in the Brier score decomposition. *Weather and Forecasting*, 23(4), 752–757.
- Tate, R. F. (1954). Correlation between a discrete and a continuous variable: Point-biserial correlation. *Annals of Mathematical Statistics*, 25(3), 603–607.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA*, 22(158), 209–212.
- Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD 2002*.
