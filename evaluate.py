import time, numpy as np, tensorflow as tf, matplotlib.pyplot as plt, PIL.Image as Image   # tools
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score  # scores
from docx import Document                                    # writes Word files
from preprocess import splits, dataset, load                 # same data as training
from gradcam import gradcam, overlay                         # heatmap

classes, tr, va, te = splits()                               # same split every time
test = dataset(te)                                           # unseen photos
model = tf.keras.models.load_model("plant_model.keras")      # main model
base = tf.keras.models.load_model("baseline.keras")          # simple model
pred = model.predict(test).argmax(1)                         # main answers
acc = accuracy_score(te[1], pred)                            # main accuracy
bacc = accuracy_score(te[1], base.predict(test).argmax(1))   # baseline accuracy
report = classification_report(te[1], pred, target_names=classes, digits=3)   # precision, recall, F1
print(report)
fig, ax = plt.subplots(figsize=(14, 14))                     # drawing sheet
ConfusionMatrixDisplay.from_predictions(te[1], pred, labels=range(len(classes)), display_labels=classes, xticks_rotation=90, colorbar=False, ax=ax)
plt.savefig("confusion_matrix.png", bbox_inches="tight")
img = load(te[0][0], 0)[0].numpy()                           # one test leaf
Image.fromarray(overlay(img, gradcam(model, img[None])[1])).save("gradcam.png")
model.predict(img[None], verbose=0)                          # warm up
t = time.time(); model.predict(img[None], verbose=0); latency = time.time() - t   # speed
d = Document()                                               # project report
d.add_heading("Automated Plant Disease Detection", 0)
for head, text in [
    ("Problem", "Manual leaf inspection is slow and error prone. This app detects disease from a leaf photo."),
    ("Dataset", f"PlantVillage, {len(tr[0])+len(va[0])+len(te[0])} images, {len(classes)} classes, split 70/15/15."),
    ("Method", "Frozen EfficientNetB0 features with a trained classification layer (no fine-tuning or augmentation, CPU limit). Baseline CNN with augmentation trained on 3000 images."),
    ("Results", f"Baseline accuracy: {bacc:.2%}. EfficientNetB0 accuracy: {acc:.2%}. Latency: {latency:.2f} s."),
    ("Limitations", "Photos have controlled backgrounds, and similar photos of one leaf may fall in different splits, so field accuracy is likely lower.")]:
    d.add_heading(head, 1); d.add_paragraph(text)
d.add_heading("Classification report", 1); d.add_paragraph(report).runs[0].font.name = "Courier New"
for pic in ["confusion_matrix.png", "gradcam.png"]: d.add_picture(pic, width=5500000)
d.save("Project_Report.docx")
