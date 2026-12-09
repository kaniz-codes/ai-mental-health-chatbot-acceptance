# Predicting Willingness to Use AI Mental-Health Chatbots

**An Explainable, Fair and Uncertainty-Aware Machine Learning Study of Trust, Security and Responsible AI**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-189FDD) ![SHAP](https://img.shields.io/badge/XAI-SHAP-8A2BE2) ![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-green)

Course project, Department of Computer Science and Engineering, Bangladesh University of Business and Technology (BUBT).

| | |
|---|---|
| **Authors** | Kaniz Fatema, Md Sajidul Islam |
| **Supervisor** | Nasirul Mumenin, Assistant Professor |

---

## Overview

AI chatbots are increasingly offered as a first point of contact for mental-health support, yet many people are reluctant to use them. This project asks: **can we predict who is willing to use an AI mental-health chatbot, and can we explain, audit and quantify the uncertainty of those predictions?**

Using a nationally representative US survey (Pew Research Center, American Trends Panel Wave 119), we train and compare four classifiers, benchmark them against the logistic-regression model of Yoo and Jang (2026), and then address four gaps in prior work:

1. **Predictive performance** – prior work reported only pseudo R²; we report accuracy, precision, recall, F1 and ROC-AUC on a held-out test set and with 5-fold cross-validation.
2. **Explainability** – SHAP values show which attitudes push a person towards "want" or "not want".
3. **Uncertainty** – a confidence band flags predictions that should be reviewed by a human.
4. **Fairness** – accuracy, true-positive rate and false-positive rate are compared across gender, race/ethnicity and age groups.
5. **External comparison** – the same approach is applied to an independent Greek survey (AIMHS, n = 428), and the effects of five shared features are compared between the USA and Greece.

## Repository structure

```
.
├── notebooks/
│   └── ai_mental_health_chatbot_acceptance.ipynb   # full analysis (with outputs)
├── figures/                                        # figures exported from the notebook
├── report/
│   ├── ML_Project_Report.pdf                       # final report (PDF)
│   ├── ML_Project_Report_AI_Mental_Health_Chatbots.docx
│   └── overleaf/                                   # LaTeX source (main.tex + figures)
├── requirements.txt
├── LICENSE
└── README.md
```

## Datasets

The raw data are **not included** in this repository. The Pew data require a free account and Pew's terms of use do not allow redistribution. Please download both datasets from the original sources:

| Dataset | Country | Respondents used | Source |
|---|---|---|---|
| Pew Research Center, American Trends Panel **Wave 119** (December 2022) | USA | 5,434 (Form 1, valid answer to the chatbot question) | https://www.pewresearch.org/dataset/american-trends-panel-wave-119/ |
| **AIMHS** – Artificial Intelligence in Mental Health Scale survey (Katsiroumpa et al., 2025) | Greece | 428 | https://doi.org/10.6084/m9.figshare.30556751 |

**Target variables**

- **USA:** question `AIMH3_W119` ("Would you want to use an AI chatbot for mental-health support?"). *Definitely / Probably want* = 1, *Probably / Definitely NOT want* = 0. 18.7% of respondents want a chatbot.
- **Greece:** AIMHS mean score above the neutral point (> 3) = 1 (Accept), otherwise 0. 33% accept.

## Method

1. **Data selection** – Form 1 respondents with a valid target; "Refused" answers removed.
2. **Leakage control** – follow-up chatbot questions (`AIMH2_W119`, `AIMH5_W119`) and, for Greece, all AIMHS items and sub-scores are excluded.
3. **Features** – 16 features: awareness of chatbots and AI, AI use and knowledge, comfort with AI in health care, perceived effects of AI on care quality, record security and racial fairness, perceived racial bias in medicine, and demographics (age, gender, race/ethnicity, education, income).
4. **Missing values (20% rule)** – columns with > 20% missing would be removed (none were); the rest are imputed with the training-set median (numeric) or mode (categorical).
5. **Split** – stratified 75% / 25% train/test split (4,075 / 1,359).
6. **Encoding** – one-hot encoding.
7. **Models** – Logistic Regression, Gaussian Naive Bayes, Random Forest and XGBoost, with class weighting to handle the 19% / 81% class imbalance.
8. **Evaluation** – accuracy, precision, recall, F1, ROC-AUC, ROC curves, train vs test AUC (overfitting check) and 5-fold cross-validation.
9. **Baseline replication** – the Yoo and Jang (2026) logistic regression is rebuilt (pseudo R² 0.142 vs 0.144 reported) and compared on the same respondents.
10. **Explainability** – SHAP (TreeExplainer) for XGBoost (USA) and Random Forest (Greece).
11. **Uncertainty** – predictions with probability between 0.35 and 0.65 are flagged as uncertain.
12. **Fairness** – group-wise accuracy, TPR and FPR.
13. **USA vs Greece** – standardized logistic-regression coefficients for five shared features.

## Key results

**USA test set (n = 1,359)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.717 | 0.369 | 0.720 | 0.488 | **0.799** | 0.777 ± 0.012 |
| Random Forest | 0.793 | 0.459 | 0.594 | 0.518 | 0.793 | 0.768 ± 0.012 |
| XGBoost | 0.725 | 0.374 | 0.705 | 0.489 | 0.787 | 0.768 ± 0.014 |
| Naive Bayes | 0.757 | 0.403 | 0.622 | 0.489 | 0.770 | 0.754 ± 0.017 |

**Comparison with Yoo and Jang (2026)** (same respondents, same test split)

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Yoo and Jang LR (replicated) | 0.816 | 0.156 | 0.242 | 0.746 |
| Our LR + class balance | 0.710 | 0.693 | 0.475 | 0.780 |

The baseline model reaches high accuracy mainly by predicting "not want" for almost everyone (recall 0.16). Our class-balanced models find about 70% of the people who would use a chatbot.

**Uncertainty (XGBoost)** – 32% of test cases fall in the uncertain band. Accuracy is 0.796 on confident predictions and 0.572 on uncertain ones, so the flag separates reliable from unreliable predictions.

**Fairness (XGBoost)** – the model is less accurate and has a higher false-positive rate for men than women (FPR 0.35 vs 0.22), for Black and Hispanic respondents than White respondents (FPR 0.47 / 0.41 vs 0.21), and for adults aged 18–29.

**Greece (AIMHS, n = 428)** – 5-fold CV AUC: Logistic Regression 0.743 ± 0.045, Random Forest 0.718 ± 0.052. Trust in AI and attitude towards AI are the strongest predictors. Across countries, AI use increases acceptance in both, while age and education act in opposite directions.

### Figures

| ROC curves (USA test set) | SHAP summary (XGBoost, USA) |
|---|---|
| ![ROC curves](figures/roc_curves.png) | ![SHAP beeswarm](figures/shap_beeswarm_xgboost.png) |
| **SHAP importance (Random Forest, Greece)** | **USA vs Greece: standardized effects** |
| ![SHAP Greece](figures/shap_greece_random_forest.png) | ![USA vs Greece](figures/usa_vs_greece_effects.png) |

The full discussion is in [`report/ML_Project_Report.pdf`](report/ML_Project_Report.pdf).

## How to run (Kaggle)

The notebook was developed on Kaggle and uses only packages that Kaggle preinstalls, so it also runs with internet turned off.

1. Download the two datasets from the links above. Save the Pew file as `pew_wave119.csv` and the Greek file as `greece_aimhs.csv`.
2. On Kaggle, go to **Datasets → New Dataset** and upload both files (keep the dataset private).
3. Go to **Code → New Notebook → File → Import Notebook** and upload `notebooks/ai_mental_health_chatbot_acceptance.ipynb`.
4. In the notebook's right panel, click **Add Input** and attach your dataset.
5. In the first code cell, change `file_path` to the path of `pew_wave119.csv` shown under **Input** (the Greek file is found automatically).
6. Click **Run All**.

**Running locally:** install the packages with `pip install -r requirements.txt`, place the two CSV files in a `data/` folder, update the two file paths in the notebook, and run it with Jupyter.

## References

- Yoo and Jang (2026). Who is willing to use AI mental health chatbots? Perceived impact of AI in healthcare predicts acceptance, with higher willingness among immigrants. *Computers in Human Behavior Reports*. https://doi.org/10.1016/j.chbr.2026.101111
- Katsiroumpa, A., et al. (2025). Development and validation of the Artificial Intelligence in Mental Health Scale: Application for AI mental health chatbots. *Healthcare*, 13(24), 3269. https://doi.org/10.3390/healthcare13243269
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
- Pew Research Center. American Trends Panel Wave 119. https://www.pewresearch.org/dataset/american-trends-panel-wave-119/

Full references are listed in the report.

## License

The source code in this repository is released under the [MIT License](LICENSE). The report and figures are the authors' work; please cite this repository if you use them. The datasets remain subject to the terms of their original providers.

## Acknowledgements

We thank our supervisor, Nasirul Mumenin, for the guidance throughout this project, and Pew Research Center and the AIMHS authors for making their data available.
