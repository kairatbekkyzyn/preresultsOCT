# OCT2017 (V3) pipeline: patient-level split, cached 224x224 images, frozen DINOv2 ViT-S/14 features,
# baselines (B1 EfficientNet-B0, B2 DINOv2 linear probe) and hybrids (HA concat, HB gated fusion).
# Written for a Kaggle notebook with a GPU. Run the "# %%" blocks one after another (or paste them as cells).
# NOT TESTED on real data or on a GPU: blocks 0-2 were tested on synthetic files only; read every block and check
# the printed numbers against what you already know (108,309 train, 1,000 test, no patient overlap).

# %% 0. CONFIG ---------------------------------------------------------------------------------------------
import os, re, json, time, glob, random
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix

INPUT = os.environ.get("OCT_INPUT", "/kaggle/input")
DATA_ROOT = os.environ.get("OCT_DATA", f"{INPUT}/oct2017-v3" if os.path.isdir(f"{INPUT}/oct2017-v3") else INPUT)  # folder that contains train/ and test/ (any depth)
WORK = os.environ.get("OCT_WORK", "/kaggle/working")
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
IMG = 224
SPLIT_SEED = 42            # fixes the patient-level train/validation split (record it in Research Log)
N_FOLDS = 10               # 1 of 10 patient groups -> about 10% of patients for validation
MAX_PER_PATIENT = None     # e.g. 20 to cut training time (train only); if you use it, write it in Research Log
PRETRAINED = True          # needs Internet ON in Kaggle (torchvision + torch.hub weights)
os.makedirs(f"{WORK}/runs", exist_ok=True); os.makedirs(f"{WORK}/ckpt", exist_ok=True)

# Restore finished runs and checkpoints from an earlier committed version of this notebook, if it was added as an input
# (Add Input -> Notebook Output Files). Finished runs are then skipped by run(); nothing is retrained.
import shutil
for _src in sorted(set(glob.glob(f"{INPUT}/**/runs", recursive=True))):          # any mount layout
    if not glob.glob(f"{_src}/OCT-*.json"): continue
    _base = os.path.dirname(_src)
    for _sub in ("runs", "ckpt"):
        for _f in glob.glob(f"{_base}/{_sub}/*"):
            _d = f"{WORK}/{_sub}/{os.path.basename(_f)}"
            if not os.path.exists(_d): shutil.copy(_f, _d)
    for _f in ("imgs.npy", "dino_s14.npy"):               # cached images and DINOv2 features: link, do not recompute or copy 5 GB
        if os.path.exists(f"{_base}/{_f}") and not os.path.exists(f"{WORK}/{_f}"): os.symlink(f"{_base}/{_f}", f"{WORK}/{_f}")
    print("restored runs/ckpt/cache from", _base)

# %% 1. INDEX + PATIENT-LEVEL SPLIT ------------------------------------------------------------------------
# File names look like CNV-1016042-1.jpeg  ->  class - patient ID - image number
pat = re.compile(r"^(CNV|DME|DRUSEN|NORMAL)-(\d+)-(\d+)\.jpe?g$", re.I)

def build_index():
    rows = []
    for p in glob.glob(os.path.join(DATA_ROOT, "**", "*.jp*g"), recursive=True):
        m = pat.match(os.path.basename(p))
        if not m:
            continue                                   # skips chest X-ray files and anything else
        parts = [x.lower() for x in os.path.normpath(p).split(os.sep)]
        split = "train" if "train" in parts else "test" if "test" in parts else None
        if split is None:
            continue
        rows.append(dict(path=p, label=CLASSES.index(m.group(1).upper()), pid=m.group(2), split=split))
    return pd.DataFrame(rows)

df = build_index()
print("DATA_ROOT:", DATA_ROOT, "| images found:", len(df))
assert len(df) > 0, f"no OCT2017 images found under {DATA_ROOT}; /kaggle/input holds: {os.listdir(INPUT)}"
print(df.groupby(["split", "label"]).size().unstack())            # expect train 37205/11348/8616/51140, test 250 each
print("patients:", df.groupby("split").pid.nunique().to_dict())  # your check: 4785 train, 635 test
shared = set(df[df.split == "train"].pid) & set(df[df.split == "test"].pid)
assert len(shared) == 0, f"patients shared between train and test: {len(shared)}"

tr = df[df.split == "train"].reset_index(drop=True)
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
_, val_idx = next(sgkf.split(tr, tr.label.values, groups=tr.pid.values))   # group = patient ID only
tr["split"] = "train"; tr.loc[val_idx, "split"] = "val"
assert not (set(tr[tr.split == "train"].pid) & set(tr[tr.split == "val"].pid)), "patient in train and val"
if MAX_PER_PATIENT:
    t = tr[tr.split == "train"].sample(frac=1, random_state=SPLIT_SEED).groupby("pid").head(MAX_PER_PATIENT)
    tr = pd.concat([t, tr[tr.split != "train"]])
df = pd.concat([tr, df[df.split == "test"]]).reset_index(drop=True)   # row i of df == image i of the cache
df.to_csv(f"{WORK}/index_split.csv", index=False)
print(df.groupby(["split", "label"]).size().unstack())
print("patients:", df.groupby("split").pid.nunique().to_dict())

# %% 2. CACHE IMAGES (grayscale, 224x224, uint8) -----------------------------------------------------------
# v2: threads instead of multiprocessing.Pool (Pool hung for >1 h on Kaggle); progress printout;
# writes to imgs_tmp.npy and renames only on success, so a partial file can never be mistaken for a complete cache.
from concurrent.futures import ThreadPoolExecutor
tmp, final = f"{WORK}/imgs_tmp.npy", f"{WORK}/imgs.npy"

def load_img(p):
    return np.asarray(Image.open(p).convert("L").resize((IMG, IMG), Image.BILINEAR), dtype=np.uint8)

def cache_images(df):
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(df), IMG, IMG))
    with ThreadPoolExecutor(8) as ex:
        for i, a in enumerate(ex.map(load_img, df.path.tolist())):
            arr[i] = a
            if i % 10000 == 0:
                print(i, round(time.time() - t0), "s", flush=True)
    arr.flush(); del arr
    os.replace(tmp, final)

if not os.path.exists(final):
    t0 = time.time(); cache_images(df); print("cached in", round(time.time() - t0), "s")

# %% 3. DINOv2 FEATURES (frozen ViT-S/14, computed once) ---------------------------------------------------
import torch, torch.nn as nn, torchvision
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)
imgs = np.load(f"{WORK}/imgs.npy")                      # about 5 GB in RAM for the full dataset
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def to_input(xb, aug=False):
    x = xb.float().div(255).unsqueeze(1)                 # [B,1,H,W] in 0..1
    if aug:                                              # light augmentation for the CNN branch only
        flip = torch.rand(x.size(0), device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
        c = 1 + 0.2 * (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5)
        b = 0.1 * (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5)
        x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1)
    return (x.repeat(1, 3, 1, 1) - MEAN) / STD

if not os.path.exists(f"{WORK}/dino_s14.npy"):
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
    feats = np.zeros((len(imgs), 384), np.float32)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
        for i in range(0, len(imgs), 256):
            xb = torch.from_numpy(np.ascontiguousarray(imgs[i:i + 256])).to(dev)
            feats[i:i + 256] = dino(to_input(xb)).float().cpu().numpy()   # CLS embedding, 384-d
    np.save(f"{WORK}/dino_s14.npy", feats); del dino
feats = np.load(f"{WORK}/dino_s14.npy")
trm = (df.split == "train").values
mu, sd = feats[trm].mean(0), feats[trm].std(0) + 1e-6   # statistics from TRAIN only
feats = (feats - mu) / sd

# %% 4. MODELS + TRAINING ----------------------------------------------------------------------------------
def mlp(i, hid=256, p=0.3):
    return nn.Sequential(nn.Linear(i, hid), nn.ReLU(), nn.Dropout(p), nn.Linear(hid, 4))

class Net(nn.Module):
    """mode: dino (B2) | cnn (B1) | concat (Hybrid A) | gated (Hybrid B) | gated_fixed (ablation: gate fixed at 0.5)"""
    def __init__(self, mode, d=256):
        super().__init__(); self.mode = mode
        if mode != "dino":
            w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if PRETRAINED else None
            m = torchvision.models.efficientnet_b0(weights=w); m.classifier = nn.Identity(); self.cnn = m  # 1280-d
        if mode == "dino": self.head = nn.Linear(384, 4)
        elif mode == "cnn": self.head = nn.Linear(1280, 4)
        elif mode == "concat": self.head = mlp(1280 + 384)
        elif mode in ("gated", "gated_fixed"):
            self.pc, self.pd = nn.Linear(1280, d), nn.Linear(384, d)
            if mode == "gated": self.gate = nn.Linear(2 * d, d)
            self.head = mlp(d)
    def forward(self, x, f):
        if self.mode == "dino": return self.head(f)
        c = self.cnn(x)
        if self.mode == "cnn": return self.head(c)
        if self.mode == "concat": return self.head(torch.cat([c, f], 1))
        uc, ud = self.pc(c), self.pd(f)
        if self.mode == "gated_fixed": return self.head(0.5 * uc + 0.5 * ud)   # ablation: no learned gate
        g = torch.sigmoid(self.gate(torch.cat([uc, ud], 1)))      # per-sample, per-feature gate
        return self.head(g * uc + (1 - g) * ud)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def batch(idx, mode, aug):
    f = torch.from_numpy(feats[idx]).to(dev)
    x = None if mode == "dino" else to_input(torch.from_numpy(np.ascontiguousarray(imgs[idx])).to(dev), aug)
    return x, f

@torch.no_grad()
def predict(model, idx, mode, bs):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        x, f = batch(idx[i:i + bs], mode, False)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            out.append(model(x, f).argmax(1).cpu().numpy())
    return np.concatenate(out)

def scores(y, p):
    return dict(macro_f1=float(f1_score(y, p, average="macro")), balanced_acc=float(balanced_accuracy_score(y, p)),
                acc=float((y == p).mean()), confusion=confusion_matrix(y, p, labels=range(4)).tolist())

def run(run_id, mode, seed, epochs, bs, lr_head, lr_backbone=1e-4, wd=1e-4, smoke=False):
    out = f"{WORK}/runs/{run_id}.json"
    if os.path.exists(out):                              # resume after an interrupted session: skip finished runs
        print(run_id, "already finished, loaded from file"); return json.load(open(out))
    set_seed(seed); t0 = time.time()
    lab = df.label.values
    tr_i = np.where(df.split == "train")[0]; va_i = np.where(df.split == "val")[0]
    if smoke:                                           # random subset (rows are sorted by class, so [:n] would give one class)
        rs = np.random.RandomState(0); tr_i, va_i = rs.choice(tr_i, 1000, replace=False), rs.choice(va_i, 300, replace=False); epochs = 2
    cnt = np.bincount(lab[tr_i], minlength=4)
    cw = torch.tensor(len(tr_i) / (4 * cnt), dtype=torch.float32, device=dev)   # inverse-frequency class weights
    model = Net(mode).to(dev)
    groups = [dict(params=model.head.parameters(), lr=lr_head)]
    if mode != "dino": groups.append(dict(params=model.cnn.parameters(), lr=lr_backbone))
    for n in ("pc", "pd", "gate"):
        if hasattr(model, n): groups.append(dict(params=getattr(model, n).parameters(), lr=lr_head))
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    lossf = nn.CrossEntropyLoss(weight=cw); rng = np.random.RandomState(seed)
    best, best_ep, hist = -1, -1, []
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr_i); tl = 0
        for i in range(0, len(perm), bs):
            idx = np.sort(perm[i:i + bs]); x, f = batch(idx, mode, True)
            y = torch.from_numpy(lab[idx]).to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                loss = lossf(model(x, f).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(idx)
        v = scores(lab[va_i], predict(model, va_i, mode, 512))
        hist.append(dict(epoch=ep, train_loss=tl / len(tr_i), val_macro_f1=v["macro_f1"], val_balanced_acc=v["balanced_acc"]))
        print(run_id, hist[-1])
        if v["macro_f1"] > best:                       # model selection on VALIDATION macro-F1 only
            best, best_ep, best_v = v["macro_f1"], ep, v
            torch.save(model.state_dict(), f"{WORK}/ckpt/{run_id}.pt")
    rec = dict(run_id=run_id, mode=mode, seed=seed, smoke=smoke, epochs=epochs, batch_size=bs, lr_head=lr_head,
               lr_backbone=None if mode == "dino" else lr_backbone, weight_decay=wd, optimizer="AdamW", amp=(dev == "cuda"),
               pretrained=PRETRAINED, class_weights="inverse frequency (train)", split_seed=SPLIT_SEED,
               max_per_patient=MAX_PER_PATIENT, n_train=int(len(tr_i)), n_val=int(len(va_i)), best_epoch=best_ep,
               val=best_v, history=hist, train_time_s=round(time.time() - t0),
               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None, test=None)
    json.dump(rec, open(f"{WORK}/runs/{run_id}.json", "w"), indent=1)
    return rec

@torch.no_grad()
def evaluate_test_once(run_id):
    """Call ONLY after the method and all settings are frozen. Loads the best-validation checkpoint."""
    rec = json.load(open(f"{WORK}/runs/{run_id}.json"))
    if rec["test"] is not None: return rec["test"]      # already evaluated: never evaluate (peek) a second time
    model = Net(rec["mode"]).to(dev); model.load_state_dict(torch.load(f"{WORK}/ckpt/{run_id}.pt"))
    te = np.where(df.split == "test")[0]
    rec["test"] = scores(df.label.values[te], predict(model, te, rec["mode"], 512))
    json.dump(rec, open(f"{WORK}/runs/{run_id}.json", "w"), indent=1); return rec["test"]

def summary(prefix):
    rows = [json.load(open(p)) for p in sorted(glob.glob(f"{WORK}/runs/{prefix}-S*.json"))]
    for k in ("val", "test"):
        v = [r[k] for r in rows if r[k]]
        if v:
            for m in ("macro_f1", "balanced_acc"):
                a = np.array([x[m] for x in v]); print(prefix, k, m, f"{a.mean():.4f} +- {a.std(ddof=1) if len(a) > 1 else 0:.4f}", "n =", len(a))

# A failed run must not stop the remaining runs when the notebook is executed unattended (Save & Run All).
_run = run
def run(*a, **k):
    try:
        return _run(*a, **k)
    except Exception:
        import traceback; print("RUN FAILED:", a[0]); traceback.print_exc()

# %% 5. SMOKE TEST (debug only, not a result) --------------------------------------------------------------
# run("OCT-SMOKE-01", "cnn", 0, epochs=2, bs=64, lr_head=1e-3, smoke=True)   # debug only, switched off

# %% 6. B2: frozen DINOv2 + linear classifier ---------------------------------------------------------------
for s in (0, 1, 2): run(f"OCT-B2-S{s}", "dino", s, epochs=30, bs=2048, lr_head=1e-3)
summary("OCT-B2")

# %% 7. B1: EfficientNet-B0 (fine-tuned) ---------------------------------------------------------------------
for s in (0, 1, 2): run(f"OCT-B1-S{s}", "cnn", s, epochs=5, bs=128, lr_head=1e-3)
summary("OCT-B1")

# %% 8. Hybrid A: concatenation + MLP ------------------------------------------------------------------------
for s in (0, 1, 2): run(f"OCT-HA-S{s}", "concat", s, epochs=5, bs=128, lr_head=1e-3)
summary("OCT-HA")

# %% 9. Hybrid B: gated fusion + MLP -------------------------------------------------------------------------
for s in (0, 1, 2): run(f"OCT-HB-S{s}", "gated", s, epochs=5, bs=128, lr_head=1e-3)
summary("OCT-HB")

# %% 10. FINAL TEST EVALUATION (once per run, only after the protocol is frozen) ----------------------------
# Protocol is frozen: nothing below changes any setting. Each run's best-validation checkpoint is evaluated once on the
# official test set (1,000 images); a result that exists is reused, never recomputed.
RUN_TEST = False            # set True only when you want the test evaluation to run
if RUN_TEST:
    _pre = PRETRAINED; PRETRAINED = False   # weights are loaded from the saved checkpoints, so no ImageNet download
    out = {}
    for p in ("B2", "B1", "HA", "HB"):
        for s_ in (0, 1, 2):
            rid = f"OCT-{p}-S{s_}"
            try:
                out[rid] = evaluate_test_once(rid)
                print(rid, "TEST macro-F1 %.4f  BA %.4f  acc %.4f" % (out[rid]["macro_f1"], out[rid]["balanced_acc"], out[rid]["acc"]))
            except Exception as e:
                print("TEST FAILED:", rid, repr(e))
        summary(f"OCT-{p}")
    json.dump(out, open(f"{WORK}/test_results.json", "w"), indent=1)
    PRETRAINED = _pre

# %% 11. ABLATION, added AFTER the main test evaluation: Hybrid B with a FIXED gate (g = 0.5, no learned gate) ------------
# Same settings, seeds and checkpoint rule as Hybrid B. Report it as a post-hoc ablation (the main protocol was frozen before).
RUN_ABLATION = True         # about 65 min of GPU for 3 seeds; needs PRETRAINED = True (Internet ON for the ImageNet weights)
if RUN_ABLATION:
    for s_ in (0, 1, 2): run(f"OCT-HBF-S{s_}", "gated_fixed", s_, epochs=5, bs=128, lr_head=1e-3)
    summary("OCT-HBF")
    _pre = PRETRAINED; PRETRAINED = False
    out_f = {}
    for s_ in (0, 1, 2):
        rid = f"OCT-HBF-S{s_}"
        try:
            out_f[rid] = evaluate_test_once(rid)
            print(rid, "TEST macro-F1 %.4f  BA %.4f  acc %.4f" % (out_f[rid]["macro_f1"], out_f[rid]["balanced_acc"], out_f[rid]["acc"]))
        except Exception as e:
            print("TEST FAILED:", rid, repr(e))
    PRETRAINED = _pre
    summary("OCT-HBF"); json.dump(out_f, open(f"{WORK}/test_results_ablation.json", "w"), indent=1)

# %% 12. INFERENCE LATENCY (from a 224x224 image to the logits; DINOv2 is run for every image by B2 and both hybrids) -----
RUN_LATENCY = True          # a few minutes of GPU; needs Internet ON once for torch.hub (DINOv2 code and weights)
if RUN_LATENCY:
    _pre = PRETRAINED; PRETRAINED = False
    dino_net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
    def bench(fn, x, n_warm=20, n=100):
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            for _ in range(n_warm): fn(x)
            if dev == "cuda": torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(n): fn(x)
            if dev == "cuda": torch.cuda.synchronize()
        return (time.perf_counter() - t) / n * 1000
    lat = {"device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "dinov2_vits14_params": sum(p.numel() for p in dino_net.parameters())}
    for bs_ in (1, 64):
        xb = torch.randn(bs_, 3, 224, 224, device=dev)
        for mode in ("dino", "cnn", "concat", "gated"):
            m = Net(mode).to(dev).eval()
            if mode == "dino": fn = lambda x: m(None, dino_net(x))
            elif mode == "cnn": fn = lambda x: m(x, None)
            else: fn = lambda x: m(x, dino_net(x))
            ms = bench(fn, xb)
            lat[f"{mode}_bs{bs_}"] = dict(ms_per_batch=round(ms, 2), ms_per_image=round(ms / bs_, 3))
            print(mode, "batch", bs_, "%.2f ms per batch, %.3f ms per image" % (ms, ms / bs_))
    json.dump(lat, open(f"{WORK}/latency.json", "w"), indent=1); PRETRAINED = _pre

# %% 13. COMPLEMENTARITY CHECK (post-hoc analysis, no setting is changed): does frozen DINOv2 (B2) classify correctly the images that
# EfficientNet-B0 (B1) gets wrong? Uses the saved best-validation checkpoints; writes complementarity.json (a few minutes of GPU).
RUN_COMPLEMENT = True
if RUN_COMPLEMENT:
    _pre = PRETRAINED; PRETRAINED = False
    P = {}                                              # P[(split, model, seed)] = predicted labels
    for sp in ("test", "val"):
        ix = np.where(df.split == sp)[0]
        for p_, mode_ in (("B2", "dino"), ("B1", "cnn"), ("HA", "concat"), ("HB", "gated")):
            for s_ in (0, 1, 2):
                m_ = Net(mode_).to(dev); m_.load_state_dict(torch.load(f"{WORK}/ckpt/OCT-{p_}-S{s_}.pt")); m_.eval()
                P[(sp, p_, s_)] = predict(m_, ix, mode_, 512); del m_
        print("predictions done:", sp)
    comp = {}
    for sp in ("test", "val"):
        ix = np.where(df.split == sp)[0]; y = df.label.values[ix]; rows = []
        for s_ in (0, 1, 2):
            c1 = P[(sp, "B1", s_)] == y; c2 = P[(sp, "B2", s_)] == y
            rows.append(dict(seed=s_, n=int(len(y)), b1_wrong=int((~c1).sum()), b2_right_among_b1_wrong=int((~c1 & c2).sum()),
                             b2_wrong=int((~c2).sum()), b1_right_among_b2_wrong=int((c1 & ~c2).sum()),
                             acc_b1=float(c1.mean()), acc_b2=float(c2.mean()), acc_either_right=float((c1 | c2).mean()),
                             both_wrong=int((~c1 & ~c2).sum())))
        comp[sp] = rows
        for r in rows:
            print(sp, "seed", r["seed"], "| B1 wrong:", r["b1_wrong"], "of which B2 right:", r["b2_right_among_b1_wrong"],
                  "| B1 acc %.4f, B2 acc %.4f, either right %.4f" % (r["acc_b1"], r["acc_b2"], r["acc_either_right"]))
    json.dump(comp, open(f"{WORK}/complementarity.json", "w"), indent=1)
    np.savez_compressed(f"{WORK}/predictions.npz", **{f"{k[0]}_{k[1]}_S{k[2]}": v for k, v in P.items()})
    PRETRAINED = _pre
