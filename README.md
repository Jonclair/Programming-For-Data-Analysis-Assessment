# Hypertension Risk Analytics and Decision-Support Application (CMP7005 PRAC1)

## Files
| File | Purpose |
|---|---|
| `CMP7005_PRAC1_Hypertension_Analysis.ipynb` | Full analysis: questions, data understanding, cleaning pipeline, UK adaptation, analysis, conclusion, references |
| `hypertension_clean.csv` | Cleaned data produced by the notebook (Section 5); read by the app |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Python packages for the app |

## Run the notebook (Google Colab)
1. Upload the notebook to Colab, then run all cells (Runtime > Run all). If asked, upload `hypertension_dataset_5000.csv`.
2. The notebook saves `hypertension_clean.csv`; download it from the Colab file panel.

## Run the dashboard locally
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
`hypertension_clean.csv` must be in the same folder as `app.py`.




