# ModelForge

An end-to-end Automated Machine Learning (AutoML) application built using Python, Streamlit, and Scikit-Learn. ModelForge automatically preprocesses datasets, detects the machine learning task type, trains multiple models, compares performance metrics, visualizes results, and allows users to export the trained model and evaluation report.

---

## Repository

[https://github.com/yashdeep-patil/ModelForge](https://github.com/yashdeep-patil/ModelForge)

---

## Key Features

- **CSV Dataset Upload**: Upload any custom tabular dataset in CSV format.
- **Automatic Task Detection**: Automatically classifies problem type as Classification or Regression based on target variable characteristics.
- **Data Preprocessing**: Automated handling of missing values, duplicate removal, constant column filtering, ID column dropping, and train/test splitting.
- **Multi-Model Training**: Trains multiple Scikit-Learn and XGBoost estimators simultaneously.
- **Performance Evaluation**: Evaluates models using standard classification metrics (Accuracy, Precision, Recall, F1 Score) or regression metrics ($R^2$ Score, MAE, RMSE).
- **Interactive Visualizations**: Correlation heatmaps, model performance comparisons, feature importance plots, and confusion matrices.
- **Artifact Export**: Download the trained model (`.pkl`) and evaluation results (`.csv`).

---

## Tech Stack

- **Python**
- **Streamlit**
- **Pandas** & **NumPy**
- **Scikit-Learn**
- **Matplotlib**
- **Joblib**
- **XGBoost**

---

## Application Workflow

1. Upload a CSV dataset via the Streamlit interface.
2. Select the target prediction column (with automated recommendations).
3. The platform executes the preprocessing and training pipeline:
   - Cleans dataset and handles missing values
   - Splits data into training and testing sets
   - Trains configured machine learning models
   - Evaluates performance and selects the best model
4. Review model comparison tables and performance visualizations.
5. Download the trained model and comparison report.

---

## Installation & Setup

1. Clone the repository

```bash
git clone https://github.com/yashdeep-patil/ModelForge.git
cd ModelForge
```

2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:
- Windows PowerShell:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- Linux / macOS:
  ```bash
  source .venv/bin/activate
  ```

3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

4. Launch the application

```bash
python -m streamlit run app.py
```

---

## Project Structure

```text
ModelForge/
│
├── app.py
├── data_loader.py
├── preprocessing.py
├── model_trainer.py
├── evaluator.py
├── predictor.py
├── explainability.py
│
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
│
├── sample_dataset/
│   └── titanic.csv
│
└── screenshots/
    ├── 01_homepage.png
    ├── 02_dataset_overview.png
    ├── 03_correlation_heatmap.png
    ├── 04_model_comparison.png
    ├── 05_model_performance.png
    └── 06_confusion_matrix.png
```

---

## Sample Dataset

A sample **Titanic dataset** is included in the `sample_dataset/` directory for immediate testing and evaluation.

---

## Future Improvements

- Hyperparameter tuning integration (e.g., GridSearchCV / RandomizedSearchCV)
- Cross-validation support during evaluation
- SHAP-based model explainability integration
- Pipeline serialization for robust unseen-data inference

---

## Acknowledgements

ModelForge is a derivative work based on [AutoML-Platform](https://github.com/ashikaas/AutoML-Platform) by Ashika Srivastava. We acknowledge and thank the original author for providing the foundational structure for this automated machine learning application.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
