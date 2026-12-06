# AAI-501 Final Project — Group 1: Human Activity Recognition Using Smartphone Sensors

Predicting six human activities (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) from waist-mounted smartphone accelerometer and gyroscope features using the **UCI Human Activity Recognition (HAR) Using Smartphones** dataset.

*M.S. in Applied Artificial Intelligence, University of San Diego · AAI-501: Introduction to Artificial Intelligence and Machine Learning*

## Project Deliverables

| Deliverable | File / Link | Description |
| :--- | :--- | :--- |
| **Final Project Report (PDF)** | [FINAL PROJECT REPORT.pdf](report%20files%20and%20presentation/FINAL%20PROJECT%20REPORT.pdf) | APA 7 final written report (23 pages: abstract, data prep, EDA, modeling, held-out evaluation, unsupervised comparison, deployment recommendations, references & contributions) plus full exported Jupyter Notebook appendix (149 pages total) |
| **Presentation Slides (PPTX)** | [Presentation.pptx](report%20files%20and%20presentation/Presentation.pptx) | 21-slide team presentation deck covering Problem & Data Integrity (Part 1), EDA, Unsupervised & Tuning (Part 2), and Results, Errors & Deployment (Part 3) |
| **Presentation Video** | [Watch on YouTube](https://www.youtube.com/watch?v=K5NS_8OkdBs) · [Team Presentation_video.mp4](report%20files%20and%20presentation/Team%20Presentation_video.mp4) | 24-minute recorded team presentation delivered equally across all three group members (YouTube stream & local 47.5 MB MP4 copy) |
| **End-to-End Notebook** | [01_data_prep_and_eda.ipynb](notebooks/01_data_prep_and_eda.ipynb) | Self-contained, PEP 8–compliant Python notebook reproducing all data cleaning, EDA, 5-fold grouped CV, feature selection, PCA, held-out test evaluation, benchmarks, feature importance, and K-Means clustering |
| **Project Planning & Milestones** | [Proposal](report%20files%20and%20presentation/Final%20Project%20Proposal.docx) · [Project Plan](report%20files%20and%20presentation/AAI_501_Final_Project_Plan.docx) · [Status Update](report%20files%20and%20presentation/Final%20Project%20Status%20Update%20Form.docx) | Initial project proposal, project plan & schedule, and Module 4 team status update form |

## Team Members & Responsibilities

| Member | Primary Responsibilities |
| :--- | :--- |
| **Mustafa Zendaki** *(Project Lead)* | GitHub version control, data preparation & EDA, Logistic Regression baseline, expanded hyperparameter tuning & overfitting analysis, multivariate `SelectFromModel` & PCA comparisons, zero-leakage held-out test evaluation & published benchmark comparison, feature importance & K-Means clustering integration, presentation slide deck design, Part 2 presentation delivery (EDA, Unsupervised & Tuning), Canvas submission |
| **Saman Zarei** | Data preparation & EDA, PEP 8 code quality, 5-fold participant-grouped modeling pipelines (Logistic Regression, Random Forest, RBF & Linear SVM), univariate ANOVA feature-selection analysis, final report authorship (EDA, modeling, performance evaluation & conclusion sections), Part 1 presentation delivery (Problem & Data Integrity) |
| **Jason (Jay) Chavis** | Supplementary classifier selection & KNN cross-validation (`Chavis-Dev`), independent duplicate & multicollinearity verification, comparative evaluation & visualizations, final report authorship (Introduction and Dataset, Cleaning, and Preparation sections), Part 3 presentation delivery (Results, Errors & Deployment) |

## Repository Structure

```text
AAI-501-Final-Project-Group-1/
├── Data/
│   ├── train/                   # Raw UCI HAR training split (7,352 windows, 21 subjects)
│   ├── test/                    # Raw UCI HAR held-out test split (2,947 windows, 9 subjects)
│   ├── features.txt             # 561 raw feature names
│   ├── features_info.txt        # Feature engineering & signal documentation
│   ├── activity_labels.txt      # Activity ID -> label mapping
│   ├── README.txt               # Original UCI HAR dataset README
│   └── processed/               # Cleaned 540-feature Parquet files (gitignored; built by notebook)
├── notebooks/
│   └── 01_data_prep_and_eda.ipynb  # Complete end-to-end notebook (Data Prep, EDA, CV Modeling, Test Eval, Benchmarks, Feature Importance & K-Means)
├── report files and presentation/
│   ├── FINAL PROJECT REPORT.pdf            # Complete APA 7 report + executed notebook appendix (149 pages)
│   ├── Presentation.pptx                   # 21-slide final presentation deck (with YouTube recording link)
│   ├── Team Presentation_video.mp4         # 24-minute recorded team presentation video
│   ├── Final Project Proposal.docx         # Initial project proposal
│   ├── AAI_501_Final_Project_Plan.docx     # Project plan and milestones
│   └── Final Project Status Update Form.docx  # Module 4 team status update form
├── reports/
│   ├── figures/                 # 15 publication-grade 300-DPI figures (01 through 15) for report & slides
│   └── tables/                  # 20 CSV audit, CV, held-out test, benchmark, feature importance & clustering tables
├── requirements.txt
└── README.md
```

## Setup & Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Execute the complete self-contained notebook end-to-end
#    (Single-threaded BLAS avoids thread oversubscription during parallel GridSearchCV)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_prep_and_eda.ipynb
```

## End-to-End Methodology & Key Results

### 1. Data Preparation, Cleaning & EDA (Zero Leakage)
- **Integrity verified:** 10,299 windows (7,352 train from 21 volunteers; 2,947 held-out test from 9 disjoint volunteers), 0 missing/infinite values, 0 duplicate rows, strict `[-1, 1]` bounds.
- **Feature cleaning (`561 -> 540` unique features):** Disambiguated **84** `bandsEnergy()` name collisions (`-X/-Y/-Z`), normalized **39** `BodyBody` naming typos, and removed **21** mathematically identical duplicate columns (detected strictly on `X_train`).
- **EDA drivers:** Severe multicollinearity (**367 / 540** features in 1,746 pairs with `|r| >= 0.95`), 18.4× scale heterogeneity motivating fold-fitted `StandardScaler`, clean Dynamic-vs-Static separation (centroids 27.1–37.6 units apart), and subtle `SITTING` vs. `STANDING` overlap (4.05 units apart along Y-axis gravity tilt).

### 2. Supervised Modeling, Feature Selection & Held-Out Test Evaluation
All hyperparameters and feature selectors were tuned strictly on the **same 5 participant-grouped CV folds** (`StratifiedGroupKFold`, saved in [train_cv_folds.csv](reports/tables/train_cv_folds.csv)) and evaluated **once** on the untouched held-out test set (`2,947` windows, 9 unseen volunteers):

| Model / Published Benchmark | Features | 5-Fold CV Macro-F1 (±SD) | Held-Out Test Macro-F1 | Held-Out Test Acc (%) | Sit↔Stand Errors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Anguita et al. (2013) — OvA RBF SVM (Published)* | 561 | — | — | **96.37%** | 71 |
| **Full-540 Linear SVM (`C=0.1`)** *(Our Best Accuracy)* | 540 | 0.9383 ± 0.0362 | **0.9616** | **96.17%** | 72 |
| *Ronao & Cho (2016) — Deep ConvNet + FFT (Published)* | Raw + FFT | — | — | 95.75% | — |
| **Full-540 RBF SVM (`C=10`)** | 540 | 0.9279 ± 0.0258 | 0.9554 | 95.62% | **66** |
| **SFM(100) + Logistic Regression (`C=1.0`)** *(Our Best Compact)* | **100** | 0.9430 ± 0.0357 | 0.9553 | **95.55%** | 77 |
| **PCA(250) + RBF SVM (`C=10, gamma=0.001`)** | 250 | 0.9363 ± 0.0249 | 0.9533 | 95.39% | 76 |
| **SFM(100) + RBF SVM (`C=10`)** *(Our #1 CV Model)* | **100** | **0.9465 ± 0.0283** | 0.9527 | **95.28%** | 81 |
| **Full-540 Logistic Regression (`C=0.5`)** | 540 | 0.9354 ± 0.0334 | 0.9506 | 95.05% | 78 |
| *Ronao & Cho (2016) — Deep ConvNet Raw (Published)* | Raw 50 Hz | — | — | 94.79% | — |
| **ANOVA(250) + RBF SVM** *(Univariate Selection)* | 250 | 0.9209 ± 0.0354 | 0.9339 | 93.45% | 101 |
| **Full-540 Random Forest** (`depth=20, leaf=4`) | 540 | 0.9057 ± 0.0474 | 0.9251 | 92.70% | 100 |
| **SFM(150) + KNN Manhattan** (`k=11, distance`) | 150 | 0.9110 ± 0.0315 | 0.9093 | 91.21% | 116 |
| *Anguita et al. (2012) — Edge MC-HF-SVM (Published)* | 561 | — | — | 89.30% | — |

### 3. Key Unique Contributions & Unsupervised Findings
- **Diagnosing & Solving Univariate Feature Selection Failure:** Proved that 6-class univariate ANOVA (`SelectKBest`) discards **15/15** top `SITTING`-vs-`STANDING` features at `k=100` (and **10/15** at `k=250`). Replacing it with fold-safe multivariate `SelectFromModel(LinearSVC)` recovered **9/15** (all 4 of the top 4 Y-axis gravity tilt features), lifting test accuracy by **`+1.83` to `+2.10 pp`** over ANOVA-250 using **60% fewer features** (`100` vs. `250`, and **82.2%** fewer than raw `561`).
- **Feature Importance Consensus:** Across `LinearSVC`, `Logistic Regression`, and `Random Forest`, Y- and X-axis gravity orientation features plus gyroscope jerk entropy dominate; `SFM-100` shifts heavily toward **Time-domain (`70%`)** and **Gyroscope (`41%`)** features.
- **Unsupervised PCA + K-Means (`X_train` only):** On `PCA(64)` (90% variance), `k = 2` achieves the highest Silhouette (`0.4313`) and recovers Dynamic vs. Static with **`99.73%` purity (`ARI = 0.9891`)** without labels. At `k = 6` (`Silhouette = 0.1405`, `NMI = 0.5611`), `LAYING` separates cleanly while `SITTING` and `STANDING` merge, confirming why supervised orientation weights are required.

### 4. Deployment Recommendations & Limitations
- **Recommended Prototype:** Evaluate **SFM(100) + Logistic Regression** (`95.55%` test accuracy; `81.5%` fewer features than cleaned `540`, `82.2%` fewer than raw `561`) as the first interpretable on-device prototype, benchmarked against **Full-540 Linear SVM** (`96.17%`).
- **Dominant Error Mode & User Variability:** `SITTING` vs. `STANDING` accounts for **72 of 113** Linear SVM test errors, and accuracy varies across unseen participants (e.g., `85.37%–89.80%` on Participant 10 vs. `>98%` on Participant 24 across top models).
- **Pre-Deployment Validation Priorities:** Benchmark real end-to-end on-device latency and battery use (including FFT feature extraction), evaluate brief user-level upright posture calibration, and validate generalization across non-waist placements (pockets, hands, wearables).

## Code Style

Every code cell in [notebooks/01_data_prep_and_eda.ipynb](notebooks/01_data_prep_and_eda.ipynb) strictly adheres to **PEP 8** (maximum 79 characters per line, clean top-level imports, zero trailing whitespace).

## References (APA 7)

- Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2012). Human activity recognition on smartphones using a multiclass hardware-friendly support vector machine. In *Ambient Assisted Living and Home Care (IWAAL 2012)* (pp. 216–223). Springer.
- Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A public domain dataset for human activity recognition using smartphones. In *Proceedings of the 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN)* (pp. 437–442). i6doc.com. https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf
- Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human activity recognition using smartphones* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K
- Ronao, C. A., & Cho, S.-B. (2016). Human activity recognition with smartphone sensors using deep learning neural networks. *Expert Systems with Applications*, 59, 235–244. https://doi.org/10.1016/j.eswa.2016.04.032
- Wang, J., Chen, Y., Hao, S., Peng, X., & Hu, L. (2019). Deep learning for sensor-based activity recognition: A survey. *Pattern Recognition Letters*, 119, 3–11. https://doi.org/10.1016/j.patrec.2018.02.010
