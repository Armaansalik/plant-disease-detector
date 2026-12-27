import numpy as np, tensorflow as tf, matplotlib             # tools
from PIL import Image                                        # resizing

def gradcam(model, x):                                       # where did the model look?
    base = model.get_layer("efficientnetb0")                 # the main brain
    with tf.GradientTape() as tape:                          # record the maths
        maps = base(x, training=False); tape.watch(maps)     # feature pictures
        p = model.get_layer("out")(model.get_layer("gap")(maps))   # predictions
        score = tf.reduce_max(p[0])                          # winning score
    w = tf.reduce_mean(tape.gradient(score, maps), axis=(1, 2))    # importance
    h = tf.nn.relu(tf.reduce_sum(maps * w[:, None, None, :], -1))[0]   # combine
    return p[0].numpy(), (h / (tf.reduce_max(h) + 1e-8)).numpy()

def overlay(img, h):                                         # paint the heatmap on the leaf
    h = np.array(Image.fromarray((h * 255).astype("uint8")).resize((224, 224)))
    return (0.6 * img + 0.4 * 255 * matplotlib.colormaps["jet"](h)[..., :3]).astype("uint8")
