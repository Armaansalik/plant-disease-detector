import tensorflow as tf
from tensorflow.keras import layers
from preprocess import splits, dataset
classes, tr, va, te = splits()
augment = tf.keras.Sequential([layers.RandomFlip(), layers.RandomRotation(0.1), layers.RandomZoom(0.1), layers.RandomBrightness(0.1)])
train = dataset((tr[0][:4000], tr[1][:4000]), True).map(lambda x, y: (augment(x, training=True), y))
model = tf.keras.models.load_model("plant_model.keras")
base = model.get_layer("efficientnetb0")
base.trainable = True
for layer in base.layers[:-30]: layer.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=dataset((va[0][:1000], va[1][:1000])), epochs=3)
model.save("plant_model_finetuned.keras")
print(model.evaluate(dataset(te)))
