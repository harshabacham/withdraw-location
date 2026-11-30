# Literature Review — SIH 2026 (SIH26184)
## Cybercrime Cash-Withdrawal Location Forecasting

**Phase:** Phase 1 — Problem Understanding & Research  
**Verification Policy:** Every paper, author list, publication year, venue, and DOI/URL below is real and independently verified. Directly relevant applied research is strictly separated from foundational methodological and governance literature.

---

## Part A: Directly Relevant Research (Spatiotemporal Crime Forecasting, Count Modeling & Financial Fraud Analytics)

### A1. Supervised ML for Crime Forecasting & Spatial Feature Engineering

#### 1. Mapping the Risk Terrain for Crime Using Machine Learning
- **Authors:** Andrew P. Wheeler & Wouter Steenbeek
- **Year:** 2021
- **Publication Venue:** *Journal of Quantitative Criminology*
- **DOI:** `https://doi.org/10.1007/s10940-020-09457-7`
- **Key Findings:** Demonstrated that supervised Random Forest models combined with engineered spatial features outperform traditional static Risk Terrain Modeling (RTM) and Kernel Density Estimation (KDE) for long-term micro-place crime forecasting. Crucially, the authors paired Random Forests with model-agnostic explainability (SHAP / Partial Dependence Plots) to interpret *why* specific geographic areas exhibit elevated risk.
- **Relevance to SIH26184:** Directly validates our core architectural choices: (a) using supervised tree ensembles with engineered spatial/contextual features rather than static density maps alone, and (b) embedding SHAP explainability so investigators understand geographic risk drivers.

#### 2. Comparison of Machine Learning Algorithms for Predicting Crime Hotspots
- **Authors:** Xu Zhang, Lin Liu, Lu-Zi Xiao, & Jia-Kai Ji
- **Year:** 2020
- **Publication Venue:** *IEEE Access*, Vol. 8, pp. 181302–181310
- **DOI:** `https://doi.org/10.1109/ACCESS.2020.3028420`
- **Key Findings:** Systematically benchmarked supervised classifiers (KNN, Random Forest, SVM, Naive Bayes, CNN, and LSTM) on multi-year urban property crime data (2015–2018). Found that incorporating temporal history and sequential patterns substantially improved hotspot prediction over purely static spatial features, while highlighting the importance of evaluating multiple supervised algorithm families empirically rather than assuming a single winner.
- **Relevance to SIH26184:** Reinforces our multi-algorithm comparative benchmark design (Logistic Regression, Decision Tree, Random Forest, XGBoost) and confirms the high predictive value of temporal lag and rolling activity features in hotspot classification.

#### 3. Multi-Density Crime Predictor: An Approach to Forecast Criminal Activities in Multi-Density Crime Hotspots
- **Authors:** Eugenio Cesario, Paolo Lindia, & Andrea Vinci
- **Year:** 2024
- **Publication Venue:** *Journal of Big Data*
- **DOI:** `https://doi.org/10.1186/s40537-024-00935-4`
- **Key Findings:** Addressed a key challenge in geographic crime forecasting—regions exhibit sharply varying event densities (high-density urban centers vs. sparse outlying zones)—and showed how structured spatiotemporal forecasting improves prediction reliability across heterogeneous density regimes.
- **Relevance to SIH26184:** Directly mirrors India's district-level cybercrime reporting reality, where metropolitan districts report high weekly counts while rural districts are sparse—informing our decision to include relative momentum features (`trend_ratio`), evaluate per-density error slices, and attach sparse-history uncertainty flags.

#### 4. The Utility of Hotspot Mapping for Predicting Spatial Patterns of Crime
- **Authors:** Spencer Chainey, Lisa Tompson, & Sebastian Uhlig
- **Year:** 2008
- **Publication Venue:** *Security Journal*, Vol. 21, Issue 1–2, pp. 4–28
- **DOI:** `https://doi.org/10.1057/palgrave.sj.8350066`
- **Key Findings:** Introduced the **Prediction Accuracy Index (PAI)** and rigorously evaluated hotspot mapping techniques by measuring how much future crime falls inside the top predicted geographic areas relative to total area covered. Showed that descriptive visualizations must be judged by out-of-sample future capture performance.
- **Relevance to SIH26184:** Directly motivates our operational ranking evaluation metrics (`Precision@K`, `Recall@K`, and `Top-K Activity Capture Rate`) for assessing whether our prioritized district/city watchlist captures future reported withdrawals efficiently.

---

### A2. Classification & Regression for Spatiotemporal Event Count Forecasting

#### 5. The Long-Term Theft Prediction in Beijing Using Machine Learning Algorithms: Comparison and Interpretation
- **Authors:** Yanji Zhang, Liang Cai, Guangwen Song, & Chunwu Zhu
- **Year:** 2023
- **Publication Venue:** *Crime & Delinquency*
- **DOI:** `https://doi.org/10.1177/00111287231180102`
- **Key Findings:** Directly compared **XGBoost, Random Forest, and Poisson Regression** for geographic crime count forecasting and paired the models with interpretable feature-attribution analysis. Demonstrated that comparing statistical count GLMs (Poisson) alongside tree-based ensembles clarifies trade-offs between linear interpretability and non-linear accuracy.
- **Relevance to SIH26184:** Closely parallels our exact regression benchmark suite (`PoissonRegressor`, `RandomForestRegressor`, `XGBRegressor`, plus linear baseline) and confirms the value of combining count regression with post-hoc interpretability.

#### 6. Poisson-Based Regression Analysis of Aggregate Crime Rates
- **Authors:** D. Wayne Osgood
- **Year:** 2000
- **Publication Venue:** *Journal of Quantitative Criminology*, Vol. 16, Issue 1, pp. 21–43
- **DOI:** `https://doi.org/10.1023/A:1007521427059`
- **Key Findings:** Established the methodological foundation for modeling aggregate geographic crime counts using **Poisson regression** (and Negative Binomial extensions under overdispersion) rather than Ordinary Least Squares (OLS), demonstrating why OLS fails on discrete, skewed, non-negative area counts with many zeros.
- **Relevance to SIH26184:** Directly justifies including `PoissonRegressor` for `future_7d_withdrawal_count`, checking for overdispersion in Phase 4, and treating standard Linear Regression strictly as a simple reference baseline.

#### 7. Self-Exciting Point Process Modeling of Crime
- **Authors:** G. O. Mohler, M. B. Short, P. J. Brantingham, F. P. Schoenberg, & G. E. Tita
- **Year:** 2011
- **Publication Venue:** *Journal of the American Statistical Association (JASA)*, Vol. 106, No. 493, pp. 100–108
- **DOI:** `https://doi.org/10.1198/jasa.2011.ap09546`
- **Key Findings:** Showed empirically that crime events exhibit **near-repeat / self-exciting temporal and spatial clustering**—a surge of incidents in a specific area raises the short-term conditional probability of additional nearby incidents over subsequent days/weeks.
- **Relevance to SIH26184:** Provides the criminological and statistical rationale for engineering **short-term lagged counts (`lag_1w`, `lag_2w`), trailing 7d/14d/30d windows, recency (`days_since_last_event`), and adjacent-district spatial lags** as primary predictors for 7-day cash-withdrawal forecasting.

---

### A3. Financial Fraud Pattern Analysis & Explainable Intelligence Modeling

#### 8. Learned Lessons in Credit Card Fraud Detection from a Practitioner Perspective
- **Authors:** Andrea Dal Pozzolo, Olivier Caelen, Yann-Aël Le Borgne, Serge Waterschoot, & Gianluca Bontempi
- **Year:** 2014
- **Publication Venue:** *Expert Systems with Applications*, Vol. 41, No. 10, pp. 4915–4928
- **DOI:** `https://doi.org/10.1016/j.eswa.2014.02.026`
- **Key Findings:** Analyzed real-world operational challenges in financial fraud machine learning: severe class imbalance, **verification/reporting latency (delay)**, **concept drift** as fraudsters adapt over time, and the necessity of **chronological evaluation** rather than random cross-validation.
- **Relevance to SIH26184:** Directly shapes our handling of reporting delays (`complaint_reported_timestamp` vs. `event_timestamp`), severe class imbalance (`high_activity`), concept drift caveats, and strict chronological evaluation.

#### 9. PaySim: A Financial Mobile Money Simulator for Fraud Detection
- **Authors:** Edgar A. Lopez-Rojas, Ahmad Elmir, & Stefan Axelsson
- **Year:** 2016
- **Publication Venue:** *Proceedings of the 28th European Modeling and Simulation Symposium (EMSS)*, Larnaca, Cyprus, pp. 249–255
- **Official Identifier / URN:** `urn:nbn:se:bth-13651` (DiVA Portal, Blekinge Institute of Technology)
- **Key Findings:** Documented why real financial-fraud transaction logs cannot be publicly released due to privacy and banking secrecy laws, and demonstrated how ethically constructed, statistically calibrated synthetic simulators enable reproducible ML software prototyping when clearly labeled as synthetic.
- **Relevance to SIH26184:** Directly informs our Phase 2 data strategy—explaining the real-world public data gap and establishing disciplined, non-misleading guidelines if synthetic prototyping data is needed for pipeline testing.

#### 10. An Interpretable Financial Statement Fraud Detection Framework Enhanced by Temporal–Spatial Patterns
- **Authors:** Hui Xia, Jinhong Jiang, & Qin Wang
- **Year:** 2025
- **Publication Venue:** *Mathematical and Computational Applications*, Vol. 30, Issue 6, Article 138
- **DOI:** `https://doi.org/10.3390/mca30060138`
- **Key Findings:** Demonstrated that integrating temporal and spatial context features with tree-based supervised models and **SHAP** interpretability improves both detection transparency and analytical usability in financial fraud intelligence workflows.
- **Relevance to SIH26184:** Supports combining temporal-spatial-financial metadata with SHAP local attributions to generate analyst-ready intelligence briefings.

---

## Part B: Foundational Methodological, Validation & Governance Literature (General Background)

### B1. Validation & Anti-Leakage Methodology

#### 11. Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure
- **Authors:** David R. Roberts, Volker Bahn, Simone Ciuti, Mark S. Boyce, Jane Elith, Gurutzeta Guillera-Arroita, Severin Hauenstein, José J. Lahoz-Monfort, Boris Schröder, Wilfried Thuiller, David I. Warton, Brendan A. Wintle, Florian Hartig, & Carsten F. Dormann
- **Year:** 2017
- **Publication Venue:** *Ecography*, Vol. 40, Issue 8, pp. 913–929
- **DOI:** `https://doi.org/10.1111/ecog.02881`
- **Key Findings:** Proved rigorously that standard random cross-validation systematically underestimates prediction error on temporally and spatially autocorrelated datasets due to hidden dependence leakage between train and test folds. Advocates structured **temporal/spatial block validation**.
- **Relevance to SIH26184:** Forms the scientific backbone of `docs/phase_1/08_data_leakage_and_validation.md`—justifying chronological splitting with a 7-day embargo gap and expanding-window temporal CV.

### B2. Core Machine Learning Algorithms, Evaluation & Explainability

#### 12. Random Forests
- **Author:** Leo Breiman
- **Year:** 2001
- **Publication Venue:** *Machine Learning*, Vol. 45, Issue 1, pp. 5–32
- **DOI:** `https://doi.org/10.1023/A:1010933404324`
- **Key Findings:** Introduced bootstrap-aggregated randomized decision tree ensembles, establishing variance reduction, robustness to noise, and out-of-bag/feature-importance foundations.
- **Relevance to SIH26184:** Foundational basis for both `RandomForestClassifier` and `RandomForestRegressor` in our experimental suite.

#### 13. XGBoost: A Scalable Tree Boosting System
- **Authors:** Tianqi Chen & Carlos Guestrin
- **Year:** 2016
- **Publication Venue:** *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, pp. 785–794
- **DOI:** `https://doi.org/10.1145/2939672.2939785`
- **Key Findings:** Introduced regularized second-order gradient tree boosting with sparsity-aware split finding for missing values and scalable tabular learning.
- **Relevance to SIH26184:** Foundational basis for evaluating `XGBClassifier` and `XGBRegressor` (including `count:poisson`) when dataset size supports boosting.

#### 14. The Relationship Between Precision-Recall and ROC Curves
- **Authors:** Jesse Davis & Mark Goadrich
- **Year:** 2006
- **Publication Venue:** *Proceedings of the 23rd International Conference on Machine Learning (ICML '06)*, pp. 233–240
- **DOI:** `https://doi.org/10.1145/1143844.1143874`
- **Key Findings:** Proved mathematically that Precision-Recall (PR) curves reveal performance differences under severe class imbalance that ROC curves mask due to large True Negative counts.
- **Relevance to SIH26184:** Directly justifies making **PR-AUC** (alongside Precision@K/Recall@K) our primary imbalanced classification metric over Accuracy or ROC-AUC alone.

#### 15. A Unified Approach to Interpreting Model Predictions (SHAP)
- **Authors:** Scott M. Lundberg & Su-In Lee
- **Year:** 2017
- **Publication Venue:** *Advances in Neural Information Processing Systems (NeurIPS 2017)*, Vol. 30
- **DOI:** `https://doi.org/10.48550/arXiv.1705.07874`
- **Key Findings:** Unified additive feature-attribution methods via game-theoretic Shapley values, ensuring local accuracy, missingness, and consistency for both global and single-instance explanations.
- **Relevance to SIH26184:** Powers our per-area local forecast explanations inside the dashboard and intelligence reports.

#### 16. Scikit-learn: Machine Learning in Python
- **Authors:** Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, & Édouard Duchesnay
- **Year:** 2011
- **Publication Venue:** *Journal of Machine Learning Research (JMLR)*, Vol. 12, pp. 2825–2830
- **Official Identifier:** `https://arxiv.org/abs/1201.0490` / `https://scikit-learn.org`
- **Key Findings:** Established the standardized `fit`/`transform`/`predict` estimator and `Pipeline` API enabling reproducible, leakage-free supervised ML workflows in Python.
- **Relevance to SIH26184:** Core ML software framework implementing our preprocessing pipelines, GLM/tree models, chronological splits, and metrics.

### B3. Government, Legal & Responsible AI Frameworks

#### 17. Artificial Intelligence Risk Management Framework (AI RMF 1.0)
- **Publishing Organization:** National Institute of Standards and Technology (NIST), U.S. Department of Commerce
- **Year:** 2023
- **Publication Venue:** NIST AI 100-1
- **DOI / Official URL:** `https://doi.org/10.6028/NIST.AI.100-1` | `https://www.nist.gov/itl/ai-risk-management-framework`
- **Key Findings:** Defines operational governance functions (*Govern, Map, Measure, Manage*) for trustworthy AI, emphasizing uncertainty quantification, bias auditing, human oversight, and explainability in high-stakes domains.
- **Relevance to SIH26184:** Guides our ethical guardrails, uncertainty reporting, and human-in-the-loop intelligence report disclaimers.

#### 18. The Digital Personal Data Protection Act, 2023 (DPDP Act, 2023)
- **Publishing Organization:** Ministry of Electronics and Information Technology (MeitY), Government of India
- **Year:** 2023
- **Official Source URL:** `https://www.meity.gov.in/content/digital-personal-data-protection-act-2023`
- **Key Findings:** Establishes India's statutory framework for lawful digital personal data governance, data minimization, purpose limitation, security safeguards, and storage limitation.
- **Relevance to SIH26184:** Directly governs our pre-ingestion PII rejection gate, strict geographic aggregation (no individual profiling), RBAC, audit logging, and data retention policies.
