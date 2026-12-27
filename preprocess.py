import os, numpy as np, tensorflow as tf, kagglehub          # folders, maths, deep learning, download
from sklearn.model_selection import train_test_split         # splits the data
DATASET = "abdallahalidev/plantvillage-dataset"                             # 38 classes: "abdallahalidev/plantvillage-dataset"
EXT = (".jpg", ".jpeg", ".png")                              # image file types
SIZE = 224                                                   # photo width and height

def images(d):                                               # list the photos in one folder
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))

def find_dir(root):                                          # find the folder holding the class folders
    def score(d):                                            # more class folders is better, prefer colour
        n = sum(bool(images(os.path.join(d, s))) for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)))
        return (n, "color" in d, -len(d))
    return max((d for d, _, _ in os.walk(root)), key=score)

def splits():                                                # 70% study, 15% mock test, 15% final exam
    root = find_dir(kagglehub.dataset_download(DATASET))     # download and locate
    classes = sorted(c for c in os.listdir(root) if os.path.isdir(os.path.join(root, c)) and images(os.path.join(root, c)))
    files, y = [], []                                        # photos and answers
    for i, c in enumerate(classes):                          # each disease
        found = images(os.path.join(root, c))                # its photos
        files += found; y += [i] * len(found)                # store both
    a, rest, ya, yrest = train_test_split(files, y, test_size=0.3, stratify=y, random_state=42)
    b, t, yb, yt = train_test_split(rest, yrest, test_size=0.5, stratify=yrest, random_state=42)
    return classes, (a, ya), (b, yb), (t, yt)

def load(f, y):                                              # open and resize one photo (pixels 0-255)
    img = tf.io.decode_image(tf.io.read_file(f), channels=3, expand_animations=False)
    return tf.image.resize(img, (SIZE, SIZE)), y

def dataset(pair, train=False):                              # conveyor belt of 32 photos
    ds = tf.data.Dataset.from_tensor_slices(pair)
    if train: ds = ds.shuffle(len(pair[0]))                  # mix only the study set
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
