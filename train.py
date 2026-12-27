import json, numpy as np, tensorflow as tf                   # tools
from tensorflow.keras import layers, callbacks               # network parts and training helpers
from preprocess import splits, dataset                       # our data recipe

classes, tr, va, te = splits()                               # get the three groups
train, val = dataset(tr, True), dataset(va)                  # build the belts
n = len(classes)                                             # number of diseases
counts = np.bincount(tr[1])                                  # photos per disease
weights = {i: len(tr[1]) / (n * c) for i, c in enumerate(counts)}   # rare diseases count more

augment = tf.keras.Sequential([layers.RandomFlip(), layers.RandomRotation(0.15), layers.RandomZoom(0.15),
    layers.RandomBrightness(0.15), layers.RandomContrast(0.15)], name="augment")   # varied practice photos

def fit(m, lr, epochs, name):                                # one training round
    m.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(train, validation_data=val, epochs=epochs, class_weight=weights, callbacks=[
        callbacks.EarlyStopping(patience=4, restore_best_weights=True),   # stop when not improving
        callbacks.ReduceLROnPlateau(patience=2, factor=0.3),              # take smaller steps when stuck
        callbacks.CSVLogger(name + ".csv", append=True), callbacks.BackupAndRestore("backup_" + name, delete_checkpoint=False)])                              # diary of scores

baseline = tf.keras.Sequential([layers.Input((224, 224, 3)), augment, layers.Rescaling(1/255),   # pixels 0-1
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),       # edges
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),       # spots
    layers.Conv2D(128, 3, activation="relu"), layers.GlobalAveragePooling2D(),  # shapes
    layers.Dense(n, activation="softmax")])                               # answer
fit(baseline, 1e-3, 5, "baseline")                                        # simple comparison model
baseline.save("baseline.keras")

base = tf.keras.applications.EfficientNetB3(include_top=False, input_shape=(224, 224, 3))  # experienced brain
base.trainable = False                                       # freeze at first
inp = tf.keras.Input((224, 224, 3))                          # photo entry
x = base(augment(inp), training=False)                       # features (it scales pixels itself)
x = layers.GlobalAveragePooling2D(name="gap")(x)             # summary
x = layers.Dropout(0.3)(x)                                   # prevents memorising
model = tf.keras.Model(inp, layers.Dense(n, activation="softmax", name="out")(x))
fit(model, 1e-3, 8, "head")                                  # stage 1: train the new answer layer
base.trainable = True                                        # stage 2: unfreeze
for layer in base.layers[:-120]: layer.trainable = False     # only the last 120 layers learn
fit(model, 3e-5, 20, "finetune")                             # careful fine-tuning
model.save("plant_model.keras")                              # trained brain
json.dump(classes, open("classes.json", "w"))                # disease names
