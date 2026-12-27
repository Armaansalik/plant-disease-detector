
import os, json, numpy as np, tensorflow as tf
from tensorflow.keras import layers
from preprocess import splits, dataset
classes, tr, va, te = splits()                              # study, mock test, final exam
n = len(classes)                                            # number of diseases
base = tf.keras.applications.EfficientNetB0(include_top=False, input_shape=(224,224,3))  # experienced reader
base.trainable = False                                      # keep its knowledge
reader = tf.keras.Sequential([base, layers.GlobalAveragePooling2D()])   # photo to short notes
os.makedirs("notes", exist_ok=True)                         # notes folder
def notes(pair, tag):                                       # make notes once
    X = []
    for i in range(0, len(pair[0]), 512):                   # 512 photos per page
        page = f"notes/{tag}_{i}.npy"
        if not os.path.exists(page) or len(np.load(page)) != len(pair[0][i:i+512]):                        # skip finished pages
            np.save(page, reader.predict(dataset((pair[0][i:i+512], pair[1][i:i+512])), verbose=0))
        X.append(np.load(page))
        print(tag, min(i+512, len(pair[0])), "of", len(pair[0]), flush=True)   # progress
    return np.concatenate(X), np.array(pair[1])
Xtr, ytr = notes(tr, "train"); Xva, yva = notes(va, "val")
out = layers.Dense(n, activation="softmax", name="out")     # answer layer
head = tf.keras.Sequential([layers.Input((1280,)), layers.Dropout(0.2), out])
head.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
head.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=30, batch_size=128, verbose=2,
         callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])   # learn from notes
inp = tf.keras.Input((224,224,3))                           # photo entry
x = layers.GlobalAveragePooling2D(name="gap")(base(inp, training=False))
tf.keras.Model(inp, out(x)).save("plant_model.keras")       # save main model
json.dump(classes, open("classes.json", "w"))               # save disease names
if not os.path.exists("baseline.keras"):                    # beginner model, only once
    small = tf.keras.Sequential([layers.Input((224,224,3)), layers.RandomFlip(), layers.RandomRotation(0.1),
        layers.RandomZoom(0.1), layers.RandomBrightness(0.1), layers.Rescaling(1/255),
        layers.Conv2D(16,3,strides=2,activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(32,3,activation="relu"), layers.GlobalAveragePooling2D(),
        layers.Dense(n, activation="softmax")])
    small.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    small.fit(dataset((tr[0][:3000], tr[1][:3000]), True), epochs=3, verbose=2)
    small.save("baseline.keras")
