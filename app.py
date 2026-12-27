import json, time, numpy as np, streamlit as st, tensorflow as tf   # tools
from PIL import Image                                        # opens photos
from gradcam import gradcam, overlay                         # heatmap

ADVICE = {"healthy": "No action needed. Keep monitoring.",   # word in name : action
    "bacterial": "Remove infected leaves; ask about copper sprays.",
    "virus": "Remove infected plants and control insects.", "mosaic": "Remove infected plants; clean tools.",
    "mite": "Check under leaves; ask about a miticide.", "greening": "Report to an agriculture officer.",
    "blight": "Remove affected leaves; ask about a suitable fungicide.", "mold": "Improve air flow; lower humidity.",
    "mildew": "Improve air flow; ask about a fungicide.", "rust": "Remove infected leaves; ask about a fungicide.",
    "rot": "Remove infected parts; ask about a fungicide.", "scab": "Clear fallen leaves; ask about a fungicide.",
    "spot": "Avoid wetting leaves; remove infected ones.", "scorch": "Remove damaged leaves; check watering."}

@st.cache_resource                                           # load only once
def load():
    return tf.keras.models.load_model("plant_model.keras"), json.load(open("classes.json"))

st.title("Plant Disease Detector")                           # heading
model, classes = load()                                      # brain and names
st.caption(f"Recognises {len(classes)} leaf classes only.")  # honest limit
file = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
if file:                                                     # photo received
    img = np.array(Image.open(file).convert("RGB").resize((224, 224)), dtype="float32")
    t = time.time(); p, h = gradcam(model, img[None])        # predict and explain
    i = int(p.argmax()); name = classes[i]                   # best answer
    st.subheader("Detected: " + " ".join(name.replace("_", " ").split()))
    st.metric("Confidence", f"{p[i]:.1%}")                   # how sure
    st.image([img.astype("uint8"), overlay(img, h)], caption=["Your leaf", "Model focus"], width=300)
    if p[i] < 0.7: st.warning("Low confidence. Try a clearer photo of one leaf.")
    else: st.info("Suggested action: " + next((v for k, v in ADVICE.items() if k in name.lower()), "Consult an expert."))
    st.caption(f"Time: {time.time()-t:.2f} s. Confirm treatment with an agriculture expert.")
