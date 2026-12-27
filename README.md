# Automated Plant Disease Detection

## Run in Google Colab (T4 GPU)
1. Upload the zip, then: `!unzip -o plant_project.zip`
2. `!pip install python-docx`
3. `!python cpu_train.py` (the longest part)
4. `!python evaluate.py` (metrics, confusion matrix, Grad-CAM, Word report)

## Deploy
Add `requirements.txt` lines for your versions, upload `app.py`, `gradcam.py`, `plant_model.keras`, `classes.json`, `requirements.txt` to GitHub, then deploy on share.streamlit.io. Choose the same Python version as Colab. Use GitHub Desktop for files over 25 MB.

## Timeline
| Date | Milestone |
|---|---|
| 24 Dec | Data preparation |
| 25 Dec | Training |
| 26 Dec | Evaluation and app |
| 27 Dec | Deployment, usability test on a phone, report |
