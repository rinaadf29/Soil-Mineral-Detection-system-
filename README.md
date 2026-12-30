# Soil Mineral Detection Software (SoilSense)
**AI-Based Soil Composition and Mineral Estimation System**  
B.E. Computer Science and Engineering Mini-Project · **PDA College of Engineering, Kalaburagi**

> **Current Model State:** The web application, REST API, SQLite database, PDF report generator, OpenCV feature extraction, and ML training pipelines are fully implemented and verified on Windows. Because no real labelled datasets are bundled in `dataset/`, the three models start in an honest **Model not trained yet** / **Dataset required** state (with **Demonstration Mode** active for image feature extraction) and never fabricate predictions or accuracy claims.

---

## 1. Problem Statement & Objectives
Traditional laboratory soil testing gives accurate composition and mineral profiles, but it can be slow and costly for routine screening. This academic mini-project builds an end-to-end local web platform to study how far machine learning can provide **preliminary** estimates.

**Objectives:**
1. Validate, preprocess, and extract colour/texture features from soil images to classify `sandy`, `clay`, `loamy`, and `silty` soils once trained.
2. Estimate macronutrients (`nitrogen`, `phosphorus`, `potassium`) strictly from physicochemical soil inputs (`ph`, `moisture`, `temperature`, `ec`) without target leakage.
3. Analyse soil minerals (`quartz`, `kaolinite`, `illite`, `calcite`, `feldspar`, `montmorillonite`) from laboratory spectra (never from RGB photos).
4. Persist prediction history in SQLite with filtering, deletion, CSV export, and styled PDF reports.
5. Enforce strict scientific integrity: never display fabricated predictions, hardcoded metrics, or fake statistics.

---

## 2. Technologies Used
- **Backend:** Python 3.13, Flask, REST APIs
- **Machine Learning & Vision:** Scikit-learn, OpenCV (`opencv-python-headless`), NumPy, Pandas, SciPy, Matplotlib, Joblib
- **Database:** SQLite (`database/soil.db`)
- **Reports & UI:** ReportLab (PDF), HTML5, CSS3 (hand-written, 100% offline — zero CDN dependencies), Vanilla JavaScript
- **Testing:** Pytest

*Note:* TensorFlow/Keras is not required for the baseline pipeline because classical models on domain-engineered colour/texture features are easier to train, evaluate, and explain in a B.E. mini-project viva when sample counts are small.

---

## 3. Project Architecture

```text
Browser  -->  Flask (app.py)  -->  Input Validation (ml/preprocessing.py)
                                        |
                                        +--> ml/image_features.py + ml/soil_classifier.py
                                        +--> ml/nutrient_prediction.py
                                        +--> ml/mineral_detection.py
                                        +--> ml/charts.py (Matplotlib PNG charts)
                                        +--> reports/pdf_report.py (ReportLab PDF)
                                        +--> database/db.py (SQLite history)

Training: dataset/  -->  scripts/train_*.py  -->  models/*/model.joblib + metadata.json
```

### Beginner-Friendly Code Guide
| File | Plain-English Purpose |
|---|---|
| `config.py` | Central folder paths, allowed extensions, upload limits, classes, and disclaimer |
| `app.py` | Flask web routes, REST API endpoints, CSRF protection, and CSV/PDF exports |
| `database/db.py` | Parameterized SQLite queries for storing, filtering, summarizing, and deleting records |
| `ml/preprocessing.py` | Input range validation, CSV reading, safe model/metadata saving and loading |
| `ml/image_features.py` | Image validation + OpenCV preprocessing + RGB/HSV, LBP, GLCM, and Canny features |
| `ml/soil_classifier.py` | Trains and compares Random Forest, Extra Trees, and SVM with `StratifiedGroupKFold` |
| `ml/nutrient_prediction.py` | Trains Random Forest, Decision Tree, and Gradient Boosting regressors for NPK |
| `ml/mineral_detection.py` | Applies SNV + Savitzky-Golay derivative to spectral CSVs + Random Forest models |
| `ml/evaluation.py` | Calculates accuracy, macro F1, confusion matrix, MAE, RMSE, and R² |
| `ml/charts.py` | Draws offline Matplotlib charts (RGB/HSV, nutrient error bars, Measured vs Predicted, spectra) |
| `reports/pdf_report.py` | Builds formatted A4 PDF reports with SoilSense branding, image preview, chart, and disclaimer |
| `scripts/inspect_dataset.py` | Inspects CSV/Excel/ZIP archives and image folders before training |
| `scripts/zenodo_info.py` | Fetches verified metadata for Zenodo record `22485202` (optional `--download`) |

---

## 4. Dataset Setup & Verified Findings

Always inspect any dataset first:
```powershell
python scripts/inspect_dataset.py
python scripts/inspect_dataset.py path\to\file.csv
python scripts/inspect_dataset.py path\to\archive.zip
```

### Zenodo Record `22485202` (Verified via Zenodo API)
- **Title:** *Controlled Soil-Extract Image Dataset and Code for NPK_Classification* (Maqsood, Umair, 2026, CC-BY-4.0)
- **DOI:** https://doi.org/10.5281/zenodo.22485202
- **Archive:** `PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results.zip` (133 MB)
- **Actual Contents:** 50 controlled soil-extract images, sample-level laboratory NPK measurements, Low/Medium/High nutrient-status labels, extracted features, fold assignments, and code.
- **Important:** Do **not** rename these images into `sandy/clay/loamy/silty` folders and do **not** assume it contains `pH`, `moisture`, `temperature`, `EC`, or XRD mineral spectra. Inspect it first using:
  ```powershell
  python scripts/zenodo_info.py
  python scripts/zenodo_info.py --download
  ```

### Open Soil Spectral Library (OSSL)
OSSL harmonizes global VisNIR and MIR spectra paired with chemical properties such as `pH`, `EC`, total `N`, `P`, and `K` — useful for the **Nutrient Estimation** module when mapped via `column_map.json`. Confirm whether any downloaded subset contains quantitative XRD labels for the six target minerals before using it for Module D.

### Folder Layout Expected by the Training Scripts
1. **Soil images (`dataset/soil_images/`):**
   ```text
   dataset/soil_images/sandy/
   dataset/soil_images/clay/
   dataset/soil_images/loamy/
   dataset/soil_images/silty/
   ```
   Minimum: 2 classes and 20 unique readable images per class. Name repeat photos of the same sample `sample7__1.jpg`, `sample7__2.jpg` so they stay in the same group during cross-validation.

2. **Nutrient CSV (`dataset/nutrient_data/nutrients.csv`):**
   Minimum 60 rows, at least one input of `ph`, `moisture`, `temperature`, `ec` and one target of `nitrogen`, `phosphorus`, `potassium`. If column names differ, add `dataset/nutrient_data/column_map.json`:
   ```json
   {
     "columns": {
       "ph": "ph.h2o_usda.a268_index",
       "ec": "ec_usda.a364_ds.m",
       "nitrogen": "n.tot_usda.a623_w.pct",
       "potassium": "k.ext_usda.a725_cmolc.kg"
     },
     "units": {
       "nitrogen": "%",
       "potassium": "cmolc/kg"
     }
   }
   ```

3. **Mineral spectral CSV (`dataset/mineral_data/minerals.csv`):**
   Minimum 60 samples and 20 numeric spectral column headers (wavelength in nm or wavenumber in cm⁻¹), plus mineral columns named after supported minerals (`quartz`, `kaolinite`, `illite`, `calcite`, `feldspar`, `montmorillonite`). Values containing only `0`/`1` train a presence classifier; quantitative columns (e.g. `kaolinite_pct`) train an abundance regressor. You can download a blank header-only template from `/mineral/template.csv`.

---

## 5. Installation & Running on Windows

### Option A: Using Anaconda Python (recommended if already installed)
```powershell
cd "c:\Users\Rinad Fatima\Downloads\soil_mineral_detection (1)\soil_mineral_detection"
C:\Users\Rinad` Fatima\anaconda3\python.exe -m pip install -r requirements.txt
C:\Users\Rinad` Fatima\anaconda3\python.exe app.py
```
Or simply double-click **`run_windows.bat`** inside the project folder.

### Option B: Using a fresh Python 3.12 / 3.13 virtual environment
```powershell
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open **http://127.0.0.1:5000** in your browser. Press `Ctrl+C` in the terminal to stop.

---

## 6. Training the ML Models
```powershell
python scripts/train_soil_classifier.py
python scripts/train_nutrient_model.py
python scripts/train_mineral_model.py
```
| Module | Candidate Algorithms | Selection Metric | Saved Only If |
|---|---|---|---|
| Soil images | Random Forest, Extra Trees, SVM (RBF) | CV macro F1 | Beats guessing & majority-class accuracy |
| Nutrients (NPK) | Random Forest, Decision Tree, Gradient Boosting | CV MAE | Beats mean baseline & test R² > 0 |
| Minerals | Random Forest Classifier / Regressor | CV macro F1 / MAE | Beats dummy baseline & test threshold |

---

## 7. REST API Documentation
| Method & Endpoint | Request | Response |
|---|---|---|
| `GET /api/status` | — | Model readiness and version for each module |
| `GET /api/metadata/<module>` | `image`, `nutrient`, or `mineral` | Real `metadata.json` scores, or 404 if untrained |
| `POST /api/predict/image` | Multipart form field `image` | `201` saved analysis record (`status: "no_model"` if untrained) |
| `POST /api/predict/nutrient` | JSON body (`ph`, `moisture`, `temperature`, `ec`, optional `nitrogen`/`phosphorus`/`potassium`) | `201` saved analysis record |
| `POST /api/predict/mineral` | Multipart form field `spectrum` (CSV) | `201` saved record, or `409` if dataset/model missing |
| `GET /api/history` | Optional `?type=`, `?status=`, `?q=` | Filtered list of saved analyses |
| `GET /api/history/<id>` | — | Single analysis record |
| `DELETE /api/history/<id>` | — | `{"deleted": id}` (also removes uploaded preview image) |
| `GET /history/export.csv` | — | Formula-safe CSV export of prediction history |
| `GET /report/<id>.pdf` | — | Downloadable A4 PDF analysis report |
| `GET /mineral/template.csv` | — | Blank header-only CSV template for mineral spectra |

Keep the server bound to `127.0.0.1` — it is designed as a local academic tool without user authentication.

---

## 8. Testing
```powershell
python -m pytest tests -v
```
**Verified Result on Windows (Python 3.13.5, Anaconda):**
`38 passed in 23.04s`

Tests cover: all web routes, static assets, 404 handling, image validation (format, empty, corrupt, size, oversized 413), parameter validation, CSRF protection, SQLite persistence across restarts, deletion cleanup, history filtering, CSV export, metadata API, blank mineral template download, PDF generation, measured-vs-predicted nutrient charts, and end-to-end training/rejection logic using temporary artificial test fixtures (never stored as real models or real soil data).

---

## 9. Limitations & Future Scope
**Known Limitations:**
- No real dataset or pre-trained model is bundled; predictions require real labelled data first.
- Soil photos are sensitive to lighting, moisture, and camera white balance; the classifier cannot reject non-soil photos (out-of-distribution).
- Physicochemical inputs (`pH`, moisture, temperature, EC) often correlate weakly with N, P, and K; a rejected nutrient model is a scientifically valid outcome.
- Mineral predictions apply strictly to laboratory spectra measured under the same protocol and range as training data.
- `pH` is recorded as measured input, not predicted.

**Future Scope:**
- Transfer-learning CNN (e.g., MobileNetV2 / EfficientNet) when a large, lab-verified texture image corpus is gathered.
- Out-of-distribution detection to reject non-soil photographs.
- Conformal / calibrated prediction intervals for statistically justified uncertainty.
- User authentication and Kannada localization for regional farmer usability.

---

## 10. Quick Viva Questions
1. **How is target leakage prevented?** Measured `N`, `P`, and `K` are never model inputs; imputers fit only inside each CV training fold; duplicates are removed; group IDs keep repeat samples in the same split.
2. **Why can't RGB photos identify quartz or kaolinite?** Ordinary camera RGB captures visible surface colour only, not molecular vibrations or crystal diffraction patterns (which require VisNIR/SWIR/MIR spectroscopy or XRD).
3. **Why does the dashboard hide accuracy when untrained?** Hardcoding or guessing metrics misrepresents model performance; metrics appear only from real `metadata.json` generated during training.
4. **Why use GroupKFold / StratifiedGroupKFold?** Multiple readings or photos of the same physical soil sample must stay together in either train or test to avoid artificially inflated scores.
