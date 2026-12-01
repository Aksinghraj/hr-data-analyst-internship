# HR Data Analyst Internship: Week 1
## Data Collection and Preparation

Cleaning and validating an HR employee dataset with Python and pandas.

**Note:** the data is simulated. It does not describe any real person or organisation.

## Files
| File | Description |
|---|---|
| `1_generate_raw_data.py` | Creates the simulated raw data with deliberate quality problems |
| `2_clean_data.py` | Cleans, validates and exports the data |
| `hr_raw_data.csv` | Raw data (520 rows, 13 columns) |
| `hr_cleaned_data.csv` | Cleaned data (500 rows, 18 columns) |
| `validation_summary.txt` | Cleaning log, validation checks and summary statistics |

## How to run
```bash
pip install -r requirements.txt
python 1_generate_raw_data.py
python 2_clean_data.py
```

## Cleaning steps
1. Trimmed extra spaces and removed 20 duplicate rows
2. Standardised department, gender and city labels
3. Converted salary and dates to correct data types
4. Blanked impossible values and exit dates earlier than joining dates
5. Recovered department from job title and filled age, salary and training hours with group medians (flagged)
6. Left missing performance ratings blank on purpose
7. Ran 11 automated validation checks

## Week 2: Statistical Analysis and Trend Identification
| File | Description |
|---|---|
| `3_analysis.py` | Descriptive statistics, charts, correlations and hypothesis tests |
| `hr_analysis_results.xlsx` | Statistical outputs and data summaries |
| `Ankit_Singh_Week2_Report.docx` | Report with findings and visualizations |
| `chart1` to `chart6` PNG files | Charts created by the script |

Run after Week 1 (uses `hr_cleaned_data.csv`):
```bash
python 3_analysis.py
```

## Week 3: Data Visualization and Reporting
| File | Description |
|---|---|
| `4_dashboard.py` | Builds the dashboard |
| `hr_dashboard.html` | Interactive dashboard (download and open in a browser) |
| `Ankit_Singh_Week3_Report.docx` | Report explaining the visualizations and recommendations |

Run: `python 4_dashboard.py`

![Dashboard preview](dashboard_preview.png)

## Week 4: Predictive Analytics (Employee Attrition)
Uses a separate **simulated** dataset. Selected model: logistic regression, test ROC AUC 0.735.

| File | Description |
|---|---|
| `5_generate_model_data.py` | Creates `hr_attrition_model_data.csv` |
| `6_attrition_model.py` | Training, tuning and evaluation |
| `attrition_model.joblib` | Saved model (scikit-learn 1.9.1) |
| `model_results.txt`, `test_predictions.csv` | Results |
| `model_*.png` | Evaluation charts |
| `Ankit_Singh_Week4_Report.docx` | Report |

```bash
python 5_generate_model_data.py
python 6_attrition_model.py
```

![ROC curves](model_roc_curves.png)
