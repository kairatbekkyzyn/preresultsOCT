# Dataset audit for the OCT2017 V3 description (fills the TBD cells). CPU is enough; no GPU needed.
# Needs, as Kaggle inputs: the dataset with the images (oct2017-v3) and the oct-runs dataset (imgs.npy, index_split.csv).
# Image sizes are read from the original files; pixel statistics and perceptual hashes use the 224x224 grayscale cache.
import os, glob, json, time
import numpy as np, pandas as pd
from PIL import Image
from scipy.fft import dctn
from concurrent.futures import ThreadPoolExecutor

INPUT = os.environ.get("OCT_INPUT", "/kaggle/input")
WORK = os.environ.get("OCT_WORK", "/kaggle/working")
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
runs_dir = next(d for d in sorted(glob.glob(f"{INPUT}/**/runs", recursive=True)) if glob.glob(f"{d}/OCT-*.json"))
base = os.path.dirname(runs_dir)
df = pd.read_csv(f"{base}/index_split.csv")                       # row i == image i of imgs.npy
imgs = np.load(f"{base}/imgs.npy", mmap_mode="r")
assert len(df) == len(imgs), (len(df), len(imgs))
print("images:", len(df), df.split.value_counts().to_dict())
df["cls"] = [CLASSES[i] for i in df.label]
df["pid"] = df.pid.astype(str)
tv = df.split.isin(["train", "val"]); df["official"] = np.where(tv, "train", "test")   # official folders (train+val = official train)
out = {}

# 1. images per patient, patients per class, patients with more than one class (official train and test)
for sp in ("train", "test"):
    d = df[df.official == sp]
    n = d.groupby("pid").size()
    out[f"images_per_patient_{sp}"] = dict(patients=int(len(n)), mean=round(float(n.mean()), 2), median=float(n.median()), max=int(n.max()), min=int(n.min()))
    out[f"patients_per_class_{sp}"] = d.groupby("cls").pid.nunique().to_dict()
    out[f"patients_with_several_classes_{sp}"] = int((d.groupby("pid").cls.nunique() > 1).sum())
print(json.dumps({k: v for k, v in out.items()}, indent=1))

# 2. original image sizes (header read only)
names = {os.path.basename(p): p for p in glob.glob(f"{INPUT}/**/*.jp*g", recursive=True)}
def size(p):
    try:
        with Image.open(names[os.path.basename(p)]) as im: return im.size
    except Exception: return (np.nan, np.nan)
t0 = time.time()
with ThreadPoolExecutor(8) as ex: wh = list(ex.map(size, df.path.tolist()))
df["w"], df["h"] = [a for a, b in wh], [b for a, b in wh]
print("sizes read in", round(time.time() - t0), "s; missing:", int(df.w.isna().sum()))
g = df.groupby(["official", "cls"])
tab = g.agg(w_min=("w", "min"), w_median=("w", "median"), w_max=("w", "max"), h_min=("h", "min"), h_median=("h", "median"), h_max=("h", "max"))
print(tab); out["image_sizes"] = {f"{a}/{b}": {k: float(v) for k, v in r.items()} for (a, b), r in tab.iterrows()}
out["image_size_counts_top"] = {f"{int(a)}x{int(b)}": int(c) for (a, b), c in df.groupby(["w", "h"]).size().sort_values(ascending=False).head(8).items()}
print(out["image_size_counts_top"])

# 3. pixel intensity per class (224x224 grayscale cache, 0-255)
means = np.array([float(imgs[i].mean()) for i in range(len(imgs))]); stds = np.array([float(imgs[i].std()) for i in range(len(imgs))])
df["pm"], df["ps"] = means, stds
tab = df.groupby("cls")[["pm", "ps"]].mean().round(2); print(tab)
out["pixel_mean_std_per_class"] = {c: dict(mean_of_image_means=float(r.pm), mean_of_image_stds=float(r.ps)) for c, r in tab.iterrows()}

# 4. perceptual hash (pHash, 64 bit) on the cache: test vs train and validation vs train
def phash(arr):
    im = Image.fromarray(np.asarray(arr)).resize((32, 32), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32)
small = np.stack([phash(imgs[i]) for i in range(len(imgs))])
low = dctn(small, axes=(1, 2), type=2, norm=None)[:, :8, :8].reshape(len(small), 64)
bits = low > np.median(low, axis=1, keepdims=True)
h = np.packbits(bits, axis=1).view(">u8").reshape(-1).astype(np.uint64)
M1, M2, M4, H01 = (np.uint64(x) for x in (0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F, 0x0101010101010101))
def pop(x):
    x = x - ((x >> np.uint64(1)) & M1); x = (x & M2) + ((x >> np.uint64(2)) & M2); x = (x + (x >> np.uint64(4))) & M4
    return ((x * H01) >> np.uint64(56)).astype(np.int16)
def min_dist(a, b, chunk=200):
    res = np.empty(len(a), np.int16)
    for i in range(0, len(a), chunk): res[i:i + chunk] = pop(a[i:i + chunk, None] ^ b[None, :]).min(1)
    return res
htr, hva, hte = h[(df.split == "train").values], h[(df.split == "val").values], h[(df.split == "test").values]
for name, a in (("test_vs_train", hte), ("val_vs_train", hva)):
    d = min_dist(a, htr)
    out[f"near_duplicates_{name}"] = {f"dist<={t}": int((d <= t).sum()) for t in (0, 2, 4, 8)} | dict(n_queries=int(len(a)))
    print(name, out[f"near_duplicates_{name}"])
json.dump(out, open(f"{WORK}/dataset_audit.json", "w"), indent=1, default=str)
print("saved", f"{WORK}/dataset_audit.json")
