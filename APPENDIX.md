# Appendix: functions, algorithms and regressions

Short definitions of the methods used in Tasks 1 to 3, with the place where each one is used. The
results are in the [README](README.md). Tasks 4 and 5 will be added when they are implemented.
Tunable values are given next to the name of their constant in `src/ivhedge/config.py`, where there
is one.

- [A. Notation and basic functions](#a-notation-and-basic-functions)
- [B. Data and features (Task 1)](#b-data-and-features-task-1)
- [C. Regimes (Task 2)](#c-regimes-task-2)
- [D. Regressions for the IV innovation (Task 3)](#d-regressions-for-the-iv-innovation-task-3)
- [E. Loss and training of the networks (Task 3)](#e-loss-and-training-of-the-networks-task-3)
- [F. Evaluation](#f-evaluation)

## A. Notation and basic functions

| Symbol | Meaning |
| --- | --- |
| $t$, $d$ | trading day (of an option quote, of the daily table) |
| $S$, $F$, $T$ | index level, option mid price, time to expiry in years (`DTE` / 365) |
| $\delta$, $\nu$ | Black-Scholes delta (negative for puts) and vega |
| $y = \Delta\sigma = \sigma_{t+1} - \sigma_t$ | innovation of the implied volatility, the target of Task 3 |
| $x$ | vector of standardised features |
| $R_d$ | regime of day $d$: 1 turbulent, 0 calm |

**Sigmoid.** Maps any number to a weight or probability between 0 and 1:

```math
\mathrm{sig}(u) = \frac{1}{1 + e^{-u}}
```

*Used in:* logistic regressions, router, gate of the network.

**ELU.** Activation of the hidden layers: linear for positive inputs, smooth and bounded below by
$-1$ for negative ones, where ReLU would be flat at zero.

```math
\mathrm{ELU}(u) = \begin{cases} u & u > 0 \\ e^{u} - 1 & u \le 0 \end{cases}
```

*Used in:* every network of Task 3.

## B. Data and features (Task 1)

**Vega from the quoted delta.** With a small dividend yield the vega follows from the delta alone,
without an interest rate ($\varphi$ and $N$ are the standard normal density and distribution):

```math
\nu = S \sqrt{T}\, \varphi\left(N^{-1}(|\delta|)\right)
```

*Used in:* `data.add_option_terms`.

**Volatility of volatility (VOV).** Standard deviation, over the last 21 trading days
(`VOV_WINDOW`), of the mean innovation of the options realised on each day:

```math
\mathrm{VOV}_d = \mathrm{sd}\left(\overline{\Delta\sigma}_{d-20}, \dots, \overline{\Delta\sigma}_{d}\right)
```

It measures how unstable the volatility surface has been lately. `VOV_VIX` is the same statistic on
the daily changes of the VIX. *Used in:* `features.add_vol_of_vol`; it defines the regimes.

**Standardisation.** Each feature is centred on its median and divided by its standard deviation,
both computed on the training window only:

```math
x_j = \frac{X_j - \mathrm{median}(X_j)}{\mathrm{sd}(X_j)}
```

The median is less sensitive to extreme days than the mean. *Used in:* `features.WindowScaler`, by
every model with several features.

**Realised and downside volatility.** Annualised standard deviation of the index log returns $r$, and
the same idea restricted to losses:

```math
\mathrm{RV}_n = \sqrt{252}\; \mathrm{sd}(r_{d-n+1}, \dots, r_d), \qquad
\mathrm{DV}_{21} = \sqrt{252}\, \sqrt{\frac{1}{21} \sum_{i=0}^{20} \min(r_{d-i}, 0)^2}
```

The difference $\mathrm{VIX}/100 - \mathrm{RV}_{21}$ is a proxy of the variance risk premium.
*Used in:* `regimes.daily_features`.

**Rolling windows.** Train on 36 months (`TRAIN_MONTHS`), forecast the next one, move one month
forward, 84 times. A row belongs to the month in which its target is realised, so nothing observed
after the model is frozen enters its estimation. *Used in:* `splits.rolling_windows`,
`regimes.month_windows`.

**Validation inside a window.** Hyper-parameters are chosen on the last 20% of the days of the
training window, never on the test month. Task 2 also leaves out the 21 days before the validation
part, because rolling statistics on the two sides would overlap. *Used in:* `regimes.run_rolling`,
`innovation.inner_split`.

## C. Regimes (Task 2)

### Definition of the regime

**Threshold rule.** A day is turbulent when its VOV exceeds a threshold:

```math
R_d = \mathbf{1}\left\{\mathrm{VOV}_d > \tau_R\right\}, \qquad \tau_R = q_{0.80}(\mathrm{VOV}\ \text{in the training window})
```

The quantile (`REGIME_QUANTILE`) is estimated again in each window. The classifiers predict
$R_{d+h}$ from what is known at the close of $d$, with $h = 1$ in the main results. Other quantiles
and rules based on the VIX or on `VOV_VIX` are compared in the README. *Used in:*
`regimes.LabelSpec`; `innovation.fit_predict_window` recomputes the same rule.

**Gaussian hidden Markov model (HMM).** The regime $Q_d$ is a hidden two-state Markov chain with
transition matrix $A$; in state $k$ the observation $o_d$ (standardised log VIX and VOV) is
Gaussian:

```math
P(Q_{d+1} = j \mid Q_d = i) = A_{ij}, \qquad o_d \mid Q_d = k \sim \mathcal{N}(\mu_k, \Sigma_k)
```

The parameters are estimated with the Baum-Welch algorithm, i.e. expectation-maximisation: compute
the probability of each state on each day given the current parameters, re-estimate the parameters
with those probabilities as weights, repeat until the likelihood stops improving. A day is then
labelled with the forward filter, which uses only the data up to that day:

```math
\alpha_d(j) \propto \mathcal{N}(o_d; \mu_j, \Sigma_j) \sum_i \alpha_{d-1}(i)\, A_{ij}, \qquad
P(Q_{d+h} \mid o_1, \dots, o_d) = \alpha_d A^h
```

The day is turbulent when the filtered probability of the state with the higher mean log VIX exceeds
0.5. *Used in:* `hmm.GaussianHMM`, as an alternative definition of the regime.

### Classifiers

**Markov persistence.** The benchmark: the frequency with which each regime was followed by a
turbulent one in the training window, $P(R_{d+h} = 1 \mid R_d)$. *Used in:* `regimes.persistence`.

**Logistic regression.** The log-odds of the turbulent regime are linear in the features. The
coefficients minimise the log-loss, plus a penalty $\Omega$ that keeps them small:

```math
p(x) = \mathrm{sig}(b_0 + b^\top x), \qquad
\min_{b_0, b}\; -C \sum_i \left[R_i \ln p_i + (1 - R_i) \ln(1 - p_i)\right] + \Omega(b)
```

A small $C$ means a strong penalty. Three versions are used:

| Version | Penalty $\Omega(b)$ | Function |
| --- | --- | --- |
| On VOV alone | practically none ($C = 10^6$) | `regimes.router_logit` |
| Ridge | $\frac{1}{2} \lVert b \rVert_2^2$: shrinks all coefficients | `regimes.logit_l2` |
| Elastic net | $\rho_1 \lVert b \rVert_1 + \frac{1 - \rho_1}{2} \lVert b \rVert_2^2$: can also set some to zero | `regimes.logit_enet` |

$C$ and the share $\rho_1$ (`l1_ratio`) are those with the lowest validation log-loss.

**Sigmoid router.** The logistic regression on VOV alone, rewritten with a threshold $\tau$ and a
sharpness $s$:

```math
\rho(v) = \mathrm{sig}\left(s\,(v - \tau)\right), \qquad s = b_1, \quad \tau = -b_0 / b_1
```

It is a smooth switch: 0.5 at $v = \tau$, close to 0 below and close to 1 above. This $\tau$ is
estimated by the regression and is not the label threshold $\tau_R$, although the two are close.
The PyTorch version adds a linear term $w^\top x + b$, which is zero for now.
*Used in:* `regimes.routing_weight`, `router.VolatilityRegimeRouter`, and `regime_blend` in Task 3.

**Linear discriminant analysis (LDA).** Assumes Gaussian features with a different mean $m_k$ in
each regime and a common covariance $\Sigma$; Bayes' rule then gives a linear score, with $\pi_k$ the
frequency of each regime:

```math
\ln \frac{P(R = 1 \mid x)}{P(R = 0 \mid x)} = (m_1 - m_0)^\top \Sigma^{-1} \left(x - \frac{m_0 + m_1}{2}\right) + \ln \frac{\pi_1}{\pi_0}
```

$\Sigma$ is estimated with Ledoit-Wolf shrinkage: the sample covariance is pulled towards a diagonal
matrix, by an amount computed from the data, which makes its inverse stable. *Used in:*
`regimes.lda`.

**Gradient-boosted trees.** A sum of small decision trees, each fitted to correct the errors (the
gradient of the log-loss) of the previous ones:

```math
G_m(x) = G_{m-1}(x) + \eta\, h_m(x), \qquad p(x) = \mathrm{sig}(G_M(x))
```

The learning rate is $\eta = 0.05$; depth (2 or 3) and number of trees $M$ (150 or 400) are chosen on
validation among three combinations. *Used in:* `regimes.gbm`.

**Platt calibration.** Boosted trees can rank days well and still give distorted probabilities. A
logistic regression on their score, fitted on the validation part, corrects them:
$p = \mathrm{sig}(\alpha G_M(x) + \beta)$. *Used in:* `regimes.gbm`.

## D. Regressions for the IV innovation (Task 3)

Everything is estimated separately for calls and puts. The index move $m$ is the return already
observed at $t$ in the `forecast` experiment and $\Delta S / S$ over the interval of the target in the
`response` experiment.

**Structural model (Hull-White).** The implied volatility reacts to the index through a quadratic
function of the delta:

```math
\hat y^{\,\mathrm{struct}} = \frac{m}{\sqrt{T}} \left(a + b\,\delta + c\,\delta^2\right) = z^\top \theta, \qquad
z = \frac{m}{\sqrt{T}} (1, \delta, \delta^2)^\top, \quad \theta = (a, b, c)^\top
```

*Used in:* `innovation.structural_design`.

**Ordinary least squares (OLS).** The coefficients that minimise the sum of squared errors, here
without intercept:

```math
\hat\theta = \arg\min_\theta \sum_i (y_i - z_i^\top \theta)^2 = (Z^\top Z)^{-1} Z^\top y
```

*Used in:* `innovation.least_squares`, for `structural`. The variant `structural_hw` estimates the
same coefficients as Hull and White do, by regressing the hedging error on the design scaled by the
vega: $\Delta F - \delta\Delta S \approx \nu z^\top \theta$.

**Ridge regression.** Least squares with a penalty on the size of the coefficients, useful when the
features are correlated; the intercept is not penalised:

```math
\hat\theta_ridge =\min_{\beta_0, \beta}\; \frac{1}{n} \sum_i (y_i - \beta_0 - \beta^\top x_i)^2 + \lambda \lVert \beta \rVert_2^2
```

$\lambda$ is chosen on validation in `RIDGE_ALPHAS`, which includes 0 (plain OLS). In `response` the
regressors $z$ are added to the features. *Used in:* `innovation.fit_ridge`.

**Neural network.** Two hidden layers of 32 ELU units (`NN_WIDTH`) turn the features into a
representation $h(x)$, and a final head gives the forecast $\hat y^{\mathrm{ml}}$. In `response` the
index move enters only in the head. Three outputs are compared:

| Model | Forecast | Idea |
| --- | --- | --- |
| `free` | $\hat y^{\mathrm{ml}}$ | no structure imposed |
| `residual` | $\hat y^{\mathrm{struct}} + \hat y^{\mathrm{ml}}$ | the network learns what Hull-White misses |
| `gated` | $\hat y^{\mathrm{struct}} + G(x)(\hat y^{\mathrm{ml}} - \hat y^{\mathrm{struct}})$ | weighted average of the two |

*Used in:* `innovation.InnovationNetwork`.

**Neural gate.** The weight of the third model, learned together with the network:

```math
G(x) = \mathrm{sig}\left(w_g^\top h(x) + b_g\right) \in (0, 1)
```

With $G$ near 0 the forecast is the structural one, near 1 that of the network. It always lies
between the two, so the network cannot push it beyond them.

**Constant blend.** The same average with one fixed weight, to test whether an adaptive gate is
worth it. With $D_i = \hat y_i^{\mathrm{free}} - \hat y_i^{\mathrm{struct}}$ on the validation part:

```math
g = \min\left(1, \max\left(0,\; \frac{\sum_i D_i\, (y_i - \hat y_i^{\,\mathrm{struct}})}{\sum_i D_i^2}\right)\right)
```

*Used in:* `innovation._blend_weight`.

**Regime blend.** Two `free` networks, one trained on calm days and one on turbulent days, mixed by
the router of Task 2: $\hat y = (1 - \rho(v))\hat y^{\mathrm{quiet}} + \rho(v)\hat y^{\mathrm{turbulent}}$.
*Used in:* `forecast` only.

## E. Loss and training of the networks (Task 3)

**Huber loss.** Quadratic for small errors, linear for large ones. With $e = \hat y - y$ and threshold
$\kappa$:

```math
H_\kappa(e) = \begin{cases} \frac{1}{2} e^2 & |e| \le \kappa \\ \kappa \left(|e| - \frac{1}{2} \kappa\right) & |e| > \kappa \end{cases}
\qquad\qquad
H_\kappa'(e) = \begin{cases} e & |e| \le \kappa \\ \kappa\, \mathrm{sign}(e) & |e| > \kappa \end{cases}
```

The two pieces join with the same value and the same slope at $|e| = \kappa$. The derivative explains
its purpose: with the squared error an observation pulls the fit in proportion to its error, here
the pull never exceeds $\kappa$, so a few violent days or bad quotes cannot dominate the estimation.
A very large $\kappa$ gives back the squared error, a very small one behaves like the absolute error.
*Used in:* `innovation.huber`, for every network. The structural model and the ridge use the squared
error.

**Choice of the threshold.** $\kappa$ is set from the residuals $u$ of the structural model on the
training rows. Errors, residuals and $\kappa$ are all in units of the standard deviation of the target:

```math
\kappa = 1.345 \times 1.4826 \times \mathrm{MAD}, \qquad
\mathrm{MAD} = \mathrm{median}\left(|u - \mathrm{median}(u)|\right)
```

$1.4826 \times \mathrm{MAD}$ is an estimate of the standard deviation that ignores outliers, and
1.345 is the usual constant that keeps 95% of the efficiency of least squares when the errors are
Gaussian. In the 84 windows $\kappa$ is between 0.64 and 0.87 (`results/task3/parameters.csv`).

**Weights.** The loss is a weighted mean:

```math
L = \frac{\sum_i w_i\, H_\kappa(e_i)}{\sum_i w_i}, \qquad w_i \propto \frac{\omega_i}{n_{\mathrm{day}(i)}}
```

where $n_{\mathrm{day}(i)}$ is the number of options in the sample on the day of row $i$: every day
counts the same, however many options it has. $\omega_i = 1$ everywhere, except in `gated_vov_weight`,
where the turbulent days have $\omega_i = 2$ (`TURBULENT_WEIGHT`). *Used in:*
`innovation.day_weights`.

**Adam.** Gradient descent on small random batches, with a step adapted to each parameter. With
$g_k$ the gradient at step $k$ and $\hat m_k$, $\hat s_k$ the bias-corrected moving averages of $g_k$
and $g_k^2$:

```math
\theta_{k+1} = \theta_k - \mathrm{lr}\, \frac{\hat m_k}{\sqrt{\hat s_k} + \epsilon}
```

Learning rate 0.001 (`NN_LR`), batches of 2,048 rows (`NN_BATCH`) and a very light L2 penalty on the
parameters (`NN_WEIGHT_DECAY`). *Used in:* `innovation.train_network`.

**Early stopping and refit.** Training stops when the validation loss has not improved for 5 epochs
(`NN_PATIENCE`), with a maximum of 40 (`NN_MAX_EPOCHS`). The network is then trained again on the
whole window for the best number of epochs found.

**Average over seeds.** The result of a network depends on its random initial weights, so each
forecast is the mean of three networks trained from different seeds (`NN_SEEDS`).

## F. Evaluation

### Regime probabilities (Task 2)

With $p_i$ the predicted probability and $R_i$ the observed regime:

| Metric | Definition | Reading |
| --- | --- | --- |
| Brier score | $\frac{1}{n} \sum_i (p_i - R_i)^2$ | squared error of the probability; lower is better |
| Brier skill | 1 - Brier(model) / Brier(persistence) | improvement on the benchmark; positive is better |
| Log-loss | $-\frac{1}{n} \sum_i [R_i \ln p_i + (1 - R_i) \ln (1 - p_i)]$ | punishes confident mistakes severely |
| ROC-AUC | probability that a turbulent day gets a higher $p$ than a calm one | 0.5 is random, 1 is perfect |
| PR-AUC | average precision over the recall levels | suited to rare classes; random gives the share of turbulent days |
| Balanced accuracy | mean of the shares of turbulent and calm days classified correctly, with cut-off 0.5 | not inflated by the larger class |
| F1 | harmonic mean of precision and recall, with cut-off 0.5 | balance of false alarms and misses |
| Cohen's kappa | $(p_o - p_e) / (1 - p_e)$, observed and chance agreement | agreement between two regime definitions |

*Used in:* `regimes.classification_metrics`, `regimes.brier_skill`, `regimes.cohen_kappa`.

### Innovation forecasts (Task 3)

**Gain.** Share of the squared error of a benchmark removed by the model:

```math
\mathrm{Gain} = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \hat y_i^{\,\mathrm{bench}})^2}
```

The benchmark is a forecast of zero (the surface does not move) or the structural model. The pooled
gain sums the errors of all the test months before taking the ratio, so violent months weigh more;
the mean gain averages the monthly ratios, so every month weighs the same. *Used in:*
`innovation.gain_table`.

**Block bootstrap.** The options of one day move together and neighbouring days resemble each other,
so rows cannot be treated as independent. The errors are summed by day, then blocks of 21 consecutive
trading days are drawn with replacement until the sample is as long as the original; the difference
in gain is recomputed on each of 2,000 such samples. The interval between their 2.5% and 97.5%
quantiles is the 95% interval: if it contains zero, the data do not tell the two models apart.
Blocks of 5 and 63 days check the sensitivity. *Used in:* `innovation.block_bootstrap`.
