# Master Reference Sources Catalog — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Phase:** Phase 1 — Problem Understanding & Research  
**Policy:** Verified real academic, government, regulatory, and technical documentation sources only.

---

## 1. Directly Relevant Peer-Reviewed Academic Literature

| Ref ID | Citation | Year | Venue | Verified DOI / Identifier | Primary Topic |
| :--- | :--- | :-: | :--- | :--- | :--- |
| **R-01** | Wheeler, A. P., & Steenbeek, W. *Mapping the Risk Terrain for Crime Using Machine Learning.* | 2021 | *Journal of Quantitative Criminology* | `10.1007/s10940-020-09457-7` | Supervised RF + SHAP for spatial crime risk |
| **R-02** | Zhang, X., Liu, L., Xiao, L.-Z., & Ji, J.-K. *Comparison of Machine Learning Algorithms for Predicting Crime Hotspots.* | 2020 | *IEEE Access* | `10.1109/ACCESS.2020.3028420` | Multi-algorithm supervised crime hotspot benchmark |
| **R-03** | Zhang, Y., Cai, L., Song, G., & Zhu, C. *The Long-Term Theft Prediction in Beijing Using Machine Learning Algorithms: Comparison and Interpretation.* | 2023 | *Crime & Delinquency* | `10.1177/00111287231180102` | XGBoost vs. RF vs. Poisson crime count forecasting |
| **R-04** | Cesario, E., Lindia, P., & Vinci, A. *Multi-density crime predictor: an approach to forecast criminal activities in multi-density crime hotspots.* | 2024 | *Journal of Big Data* | `10.1186/s40537-024-00935-4` | Multi-density spatiotemporal hotspot forecasting |
| **R-05** | Osgood, D. W. *Poisson-Based Regression Analysis of Aggregate Crime Rates.* | 2000 | *Journal of Quantitative Criminology* | `10.1023/A:1007521427059` | Poisson count modeling for area-level crime |
| **R-06** | Chainey, S., Tompson, L., & Uhlig, S. *The Utility of Hotspot Mapping for Predicting Spatial Patterns of Crime.* | 2008 | *Security Journal* | `10.1057/palgrave.sj.8350066` | Spatial forecast accuracy evaluation (PAI / hit rate) |
| **R-07** | Mohler, G. O., Short, M. B., Brantingham, P. J., Schoenberg, F. P., & Tita, G. E. *Self-Exciting Point Process Modeling of Crime.* | 2011 | *Journal of the American Statistical Association* | `10.1198/jasa.2011.ap09546` | Spatiotemporal near-repeat / lag dynamics |
| **R-08** | Dal Pozzolo, A., Caelen, O., Le Borgne, Y.-A., Waterschoot, S., & Bontempi, G. *Learned lessons in credit card fraud detection from a practitioner perspective.* | 2014 | *Expert Systems with Applications* | `10.1016/j.eswa.2014.02.026` | Fraud imbalance, reporting delay, drift & temporal eval |
| **R-09** | Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. *PaySim: A financial mobile money simulator for fraud detection.* | 2016 | *28th European Modeling & Simulation Symposium (EMSS)* | `urn:nbn:se:bth-13651` | Ethical synthetic simulation for financial fraud ML |
| **R-10** | Xia, H., Jiang, J., & Wang, Q. *An Interpretable Financial Statement Fraud Detection Framework Enhanced by Temporal–Spatial Patterns.* | 2025 | *Mathematical and Computational Applications* | `10.3390/mca30060138` | SHAP explainability + temporal-spatial fraud patterns |

---

## 2. Foundational ML, Validation & Explainability Literature (Background)

| Ref ID | Citation | Year | Venue | Verified DOI / Identifier | Primary Topic |
| :--- | :--- | :-: | :--- | :--- | :--- |
| **B-01** | Roberts, D. R., Bahn, V., Ciuti, S., et al. *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* | 2017 | *Ecography* | `10.1111/ecog.02881` | Block / chronological CV to prevent leakage |
| **B-02** | Breiman, L. *Random Forests.* | 2001 | *Machine Learning* | `10.1023/A:1010933404324` | Bagged tree ensembles |
| **B-03** | Chen, T., & Guestrin, C. *XGBoost: A Scalable Tree Boosting System.* | 2016 | *ACM SIGKDD (KDD '16)* | `10.1145/2939672.2939785` | Regularized gradient tree boosting |
| **B-04** | Davis, J., & Goadrich, M. *The Relationship Between Precision-Recall and ROC Curves.* | 2006 | *ICML '06* | `10.1145/1143844.1143874` | PR-AUC vs. ROC-AUC under class imbalance |
| **B-05** | Lundberg, S. M., & Lee, S.-I. *A Unified Approach to Interpreting Model Predictions.* | 2017 | *NeurIPS 2017* | `10.48550/arXiv.1705.07874` | SHAP game-theoretic explainability |
| **B-06** | Pedregosa, F., Varoquaux, G., Gramfort, A., et al. *Scikit-learn: Machine Learning in Python.* | 2011 | *JMLR* | `arXiv:1201.0490` | Python ML pipeline & preprocessing standard |

---

## 3. Official Government, Regulatory & Geospatial Reference Portals

| Ref ID | Organization / Portal Name | Official URL | Role in SIH26184 |
| :--- | :--- | :--- | :--- |
| **G-01** | **Indian Cyber Crime Coordination Centre (I4C) — National Cyber Crime Reporting Portal (NCRP / Helpline 1930)** | `https://cybercrime.gov.in` | Official Ministry of Home Affairs (MHA) context for Indian cybercrime & Citizen Financial Cyber Fraud Reporting workflow. |
| **G-02** | **National Crime Records Bureau (NCRB) — Crime in India** | `https://ncrb.gov.in` | Official annual state-wise & crime-head-wise Indian cybercrime statistics (macro contextual reference). |
| **G-03** | **Open Government Data (OGD) Platform India** | `https://data.gov.in` | Official Indian open-data catalog hosting periodic NCRB summary tables and public datasets. |
| **G-04** | **Reserve Bank of India (RBI) — Annual Reports & IFSC/MICR Directory** | `https://www.rbi.org.in` & `https://www.rbi.org.in/Scripts/IFSCMICRDetails.aspx` | Official banking fraud trend reports (≥₹1 lakh) and canonical bank/branch identifier normalization reference. |
| **G-05** | **Local Government Directory (LGD), Ministry of Panchayati Raj, Govt. of India** | `https://lgdirectory.gov.in` | Authoritative standardized Indian State, District, Sub-district, and Urban Local Body codes for geographic normalization. |
| **G-06** | **Indian Computer Emergency Response Team (CERT-In)** | `https://www.cert-in.org.in` | Official national cybersecurity incident advisories and reporting standards context. |
| **G-07** | **Ministry of Electronics and Information Technology (MeitY) — Digital Personal Data Protection Act, 2023** | `https://www.meity.gov.in/content/digital-personal-data-protection-act-2023` | Legal basis for PII minimization, privacy safeguards, and retention policies. |
| **G-08** | **NIST AI Risk Management Framework (AI RMF 1.0)** | `https://www.nist.gov/itl/ai-risk-management-framework` (`DOI: 10.6028/NIST.AI.100-1`) | International standard for responsible, transparent, uncertainty-aware AI systems. |
| **G-09** | **FBI Internet Crime Complaint Center (IC3)** | `https://www.ic3.gov` | International comparative reference for annual cybercrime complaint reporting taxonomies and loss patterns. |
| **G-10** | **Chicago Data Portal ("Crimes - 2001 to Present")** | `https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-present/ijzp-q8t2` | Public open benchmark for spatiotemporal crime pipeline engineering (non-Indian physical crime; structural reference only). |
| **G-11** | **NYC Open Data ("NYPD Complaint Data")** | `https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Historic/5uac-wuy4` | Public open benchmark for timestamped complaint records (non-Indian street crime; structural reference only). |
| **G-12** | **UK Police Open Data Portal** | `https://data.police.uk` | Open-government crime reporting example demonstrating block-level/snap-point privacy anonymization practices. |
