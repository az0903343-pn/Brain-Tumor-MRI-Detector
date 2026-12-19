# =====================================================================================
#  Brain Tumor MRI model  +  "not_mri" class   (5 classes)
#  Run this in your Kaggle notebook (the one that has "Brain Tumor MRI Dataset" attached).
#
#  Before running:   Settings -> Accelerator: GPU T4 x2     and     Internet: ON
#  Paste the WHOLE file into ONE cell and run it (takes ~15-25 minutes).
#
#  Output (in /kaggle/working):   brain_tumor_model.keras   +   class_names.json
#  -> download both and upload them to GitHub (replace the old files).
# =====================================================================================
import glob
import json
import os
import pathlib
import random
import shutil

import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED, IMG, BATCH = 42, 224, 32
WORK = "/kaggle/working"
DATA = f"{WORK}/data_5class"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
EXTRA_NEG_DIR = ""     # OPTIONAL: path of a folder with your own non-MRI pictures (apples, people, drawings ...)
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
shutil.rmtree(DATA, ignore_errors=True)

# ------------------------------------------------------------------ 1. collect the real MRI images
parents = []
for root, dirs, files in os.walk("/kaggle/input"):
    if os.path.basename(root).lower() == "glioma":
        parents.append(os.path.dirname(root))
assert parents, "Brain tumor MRI dataset not found in /kaggle/input - add it to the notebook (Add Input)."

mri = {}
for parent in parents:
    for cname in sorted(os.listdir(parent)):
        cdir = os.path.join(parent, cname)
        if os.path.isdir(cdir):
            fs = [os.path.join(cdir, f) for f in os.listdir(cdir) if f.lower().endswith(IMG_EXT)]
            if fs:
                mri.setdefault(cname.lower(), []).extend(fs)
print("MRI classes:", {k: len(v) for k, v in mri.items()})

n_train_total, n_test_total = 0, 0
for cname, files in mri.items():
    random.shuffle(files)
    n_test = int(0.15 * len(files))
    for split, chunk in (("test", files[:n_test]), ("train", files[n_test:])):
        out = f"{DATA}/{split}/{cname}"
        os.makedirs(out, exist_ok=True)
        for i, f in enumerate(chunk):
            shutil.copy(f, f"{out}/{i}_{os.path.basename(f)}")
    n_test_total += n_test
    n_train_total += len(files) - n_test
NEG_TRAIN = n_train_total // len(mri)     # about as many "not_mri" pictures as one MRI class
NEG_TEST = n_test_total // len(mri)
print("MRI train/test images:", n_train_total, n_test_total, "| not_mri target:", NEG_TRAIN, NEG_TEST)

# ------------------------------------------------------------------ 2. build the "not_mri" class
def to_pil(item):
    if isinstance(item, Image.Image):
        return item
    if isinstance(item, np.ndarray):
        return Image.fromarray(item.astype("uint8"))
    return Image.open(item)


def synth(seed):
    r = random.Random(seed)
    kind = r.choice(["solid", "gradient", "noise", "shapes"])
    if kind == "solid":
        return Image.new("RGB", (IMG, IMG), tuple(r.randrange(256) for _ in range(3)))
    if kind == "gradient":
        a, b = np.random.rand(3) * 255, np.random.rand(3) * 255
        t = np.linspace(0, 1, IMG)[None, :, None]
        arr = (a * (1 - t) + b * t) * np.ones((IMG, 1, 1))
        return Image.fromarray(arr.astype("uint8"))
    if kind == "noise":
        return Image.fromarray((np.random.rand(IMG, IMG, 3) * 255).astype("uint8"))
    im = Image.new("RGB", (IMG, IMG), tuple(r.randrange(256) for _ in range(3)))
    d = ImageDraw.Draw(im)
    for _ in range(r.randint(3, 9)):
        x0, y0 = r.randrange(IMG), r.randrange(IMG)
        box = [x0, y0, x0 + r.randrange(20, 120), y0 + r.randrange(20, 120)]
        col = tuple(r.randrange(256) for _ in range(3))
        d.ellipse(box, fill=col) if r.random() < .5 else d.rectangle(box, fill=col)
    return im


sources = {}   # name -> (list_of_items, share_of_the_not_mri_class)

# (a) flowers photos
try:
    tar = tf.keras.utils.get_file("flower_photos.tar",
        origin="https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz", extract=True)
    sources["flowers"] = (glob.glob(str(pathlib.Path(tar).with_suffix("")) + "/*/*.jpg"), 0.20)
except Exception as e:
    print("flowers skipped:", e)

# (b) Caltech-101 (objects, animals, faces, ...). The 'brain' category is excluded on purpose.
try:
    import tensorflow_datasets as tfds
    ds, info = tfds.load("caltech101", split="train", with_info=True)
    names = info.features["label"].names
    items = []
    for ex in tfds.as_numpy(ds):
        if names[int(ex["label"])].lower() in ("brain",):
            continue
        items.append(ex["image"])
        if len(items) >= 2500:
            break
    sources["caltech101"] = (items, 0.35)
except Exception as e:
    print("caltech101 skipped:", e)

# (c) CIFAR-100 (it contains apples, oranges, pears ... which is exactly what people upload to test)
try:
    (xc, _), (xt, _) = keras.datasets.cifar100.load_data()
    allc = np.concatenate([xc, xt])
    idx = np.random.permutation(len(allc))[:2500]
    sources["cifar100"] = ([Image.fromarray(allc[i]).resize((IMG, IMG), Image.BICUBIC) for i in idx], 0.20)
except Exception as e:
    print("cifar100 skipped:", e)

# (d) synthetic images + (e) your own pictures
sources["synthetic"] = (list(range(800)), 0.10)
if EXTRA_NEG_DIR:
    own = [str(p) for p in pathlib.Path(EXTRA_NEG_DIR).rglob("*") if p.suffix.lower() in IMG_EXT]
    sources["own"] = (own, 0.15)

for s in ("train", "test"):
    os.makedirs(f"{DATA}/{s}/not_mri", exist_ok=True)

counter = 0
for name, (items, share) in sources.items():
    items = list(items)
    random.shuffle(items)
    q_test, q_train = max(1, int(share * NEG_TEST)), max(1, int(share * NEG_TRAIN))
    if name == "own":                       # use every picture the user gave
        q_test = max(1, int(0.15 * len(items))); q_train = len(items) - q_test
    plan = [("test", items[:q_test]), ("train", items[q_test:q_test + q_train])]
    for split, chunk in plan:
        for it in chunk:
            try:
                im = synth(it) if name == "synthetic" else to_pil(it).convert("RGB")
                if random.random() < 0.35:                 # also grayscale non-MRI pictures
                    im = im.convert("L").convert("RGB")
                im = im.resize((IMG, IMG))
                im.save(f"{DATA}/{split}/not_mri/{name}_{counter}.jpg", quality=random.randint(70, 95))
                counter += 1
            except Exception:
                pass
print("not_mri pictures written:", {s: len(os.listdir(f'{DATA}/{s}/not_mri')) for s in ('train', 'test')})

# ------------------------------------------------------------------ 3. datasets
kw = dict(image_size=(IMG, IMG), batch_size=BATCH, label_mode="int", seed=SEED)
train_ds = keras.utils.image_dataset_from_directory(f"{DATA}/train", validation_split=0.15, subset="training", **kw)
val_ds = keras.utils.image_dataset_from_directory(f"{DATA}/train", validation_split=0.15, subset="validation", **kw)
test_ds = keras.utils.image_dataset_from_directory(f"{DATA}/test", image_size=(IMG, IMG), batch_size=BATCH,
                                                   label_mode="int", shuffle=False)
class_names = train_ds.class_names
print("CLASSES:", class_names)
AUTO = tf.data.AUTOTUNE
train_ds, val_ds, test_ds = (d.prefetch(AUTO) for d in (train_ds, val_ds, test_ds))

# ------------------------------------------------------------------ 4. model (MobileNetV2 transfer learning)
base = keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False
inputs = keras.Input((IMG, IMG, 3))
x = layers.RandomFlip("horizontal")(inputs)
x = layers.RandomRotation(0.06)(x)
x = layers.RandomZoom(0.12)(x)
x = layers.RandomContrast(0.15)(x)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)       # the Streamlit app detects this layer and feeds 0-255 pixels
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = keras.Model(inputs, outputs)

model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
stop = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
print("---- stage 1: training the new top layers")
model.fit(train_ds, validation_data=val_ds, epochs=6, callbacks=[stop])

print("---- stage 2: fine-tuning the last layers of MobileNetV2")
base.trainable = True
for l in base.layers[:-40]:
    l.trainable = False
for l in base.layers:
    if isinstance(l, layers.BatchNormalization):
        l.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
stop2 = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[stop2])

# ------------------------------------------------------------------ 5. evaluation
from sklearn.metrics import classification_report, confusion_matrix
y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
print("\nTEST ACCURACY: %.2f%%" % (100 * (y_true == y_pred).mean()))
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))
print("Confusion matrix (rows = real, cols = predicted):\n", confusion_matrix(y_true, y_pred))

# ------------------------------------------------------------------ 6. save (small file, no optimizer)
export = keras.models.clone_model(model)
export.set_weights(model.get_weights())
out_model = f"{WORK}/brain_tumor_model.keras"
export.save(out_model)
json.dump(class_names, open(f"{WORK}/class_names.json", "w"))
size = os.path.getsize(out_model) / 1024 ** 2
print(f"\nSAVED: {out_model}  ({size:.1f} MB)  +  class_names.json")
if size > 24:
    print("WARNING: file is bigger than 24 MB - GitHub web upload limit is 25 MB.")

# quick check: reload and compare
re = keras.models.load_model(out_model, compile=False)
xb, _ = next(iter(test_ds))
print("reload check, max difference:", float(np.abs(re.predict(xb, verbose=0) - model.predict(xb, verbose=0)).max()))


def check_image(path):
    """Test any picture:  check_image('/kaggle/input/.../some.jpg')"""
    im = Image.open(path).convert("RGB").resize((IMG, IMG))
    p = re.predict(np.expand_dims(np.array(im, dtype="float32"), 0), verbose=0)[0]
    for n, v in sorted(zip(class_names, p), key=lambda t: -t[1]):
        print(f"{n:12s} {v * 100:6.2f}%")
