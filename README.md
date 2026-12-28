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

## Live app
https://plant-disease-detector-b3f6tnkpmrnkylkux4lanv.streamlit.app

## Data preprocessing
PlantVillage (38 classes), split 70/15/15, images resized to 224x224.

## Training
cpu_train.py: frozen EfficientNetB0 with a new classification layer (fine-tuning was tried separately in finetune.py: 93.56%). Test accuracy: 98.28%.
train.py is an unused GPU fine-tuning version.

## App usage
Upload one clear leaf photo to see the disease, confidence, heatmap and advice.
