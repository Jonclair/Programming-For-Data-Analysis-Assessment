# Hypertension Risk Analytics and Decision-Support Application (CMP7005 PRAC1)

A family-history-led analysis of 5,000 patient records, adapted for a UK primary care audience, with a Streamlit dashboard.
The dashboard is an educational exploration tool. It is **not** a diagnostic or prediction tool.

## Files
| File | Purpose |
|---|---|
| `CMP7005_PRAC1_Hypertension_Analysis.ipynb` | Full analysis: questions, data understanding, cleaning pipeline, UK adaptation, analysis, conclusion, references |
| `hypertension_dataset_5000.csv` | Raw dataset (from Moodle) - add this to the repository |
| `hypertension_clean.csv` | Cleaned data produced by the notebook (Section 5); read by the app |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Python packages for the app |

## Run the notebook (Google Colab)
1. Upload the notebook to Colab, then run all cells (Runtime > Run all). If asked, upload `hypertension_dataset_5000.csv`.
2. The notebook saves `hypertension_clean.csv`; download it from the Colab file panel.

## Run the dashboard locally
```
pip install -r requirements.txt
streamlit run app.py
```
`hypertension_clean.csv` must be in the same folder as `app.py`.

## Share the dashboard (optional)
Push `app.py`, `requirements.txt` and `hypertension_clean.csv` to GitHub, then deploy from the repository on Streamlit Community Cloud.

## Suggested repository layout
```
README.md
app.py
requirements.txt
data/            (raw and cleaned CSV - update DATA_FILE paths if you move them)
notebook/        (the .ipynb)
```
