"""Block 3b - Deep Learning on temporal data: GRU over the last T vital-sign measurements.
Implemented from scratch in NumPy (full backpropagation-through-time + Adam) because PyTorch could not be installed
in the build sandbox (disk limit)."""
import numpy as np, json, os
from .ml import LEVELS, level_from_score, severity_score
T = 8
CH = ["hr", "sbp", "spo2", "rr", "temp"]
SCALE = np.array([100., 110., 95., 18., 37.]); SPREAD = np.array([30., 25., 6., 6., 1.5])

def gen_sequences(n=4000, seed=1):
    """Trajectories of T steps. Label = acuity of the final state PLUS a trend term (rapid deterioration),
    so that the sequence carries information a single snapshot does not."""
    rng = np.random.default_rng(seed)
    X, y, snap = [], [], []
    for _ in range(n):
        k0 = rng.choice(4, p=[.45, .30, .17, .08])
        base = np.array([[74, 124, 98, 15, 36.7], [82, 118, 97, 16, 37.0], [92, 110, 95.5, 18, 37.4], [102, 104, 94, 20, 37.8]][k0], float)
        base += rng.normal(0, [8, 8, 1, 2, .3])
        mode = rng.choice(["stable", "improving", "deteriorating", "rapid"], p=[.40, .15, .30, .15])
        slope = {"stable": 0, "improving": -1, "deteriorating": 1, "rapid": 2}[mode] * rng.uniform(.6, 1.2)
        d = np.array([3.5, -4.0, -0.7, 0.6, 0.09]) * slope
        seq = np.array([base + d * t + rng.normal(0, [2, 2, .4, .5, .08]) for t in range(T)])
        seq[:, 2] = np.clip(seq[:, 2], 70, 100)
        age = np.clip(rng.normal(55, 18), 1, 95); chest, sob = rng.random() < .2 + .1 * k0, rng.random() < .2 + .1 * k0
        last = seq[-1]
        sc = severity_score(age, last[0], last[1], last[2], last[4], last[3], chest, sob, 0)
        drop = (seq[0, 2] - last[2]) + (seq[0, 1] - last[1]) / 8 + (last[0] - seq[0, 0]) / 10
        sc += 2.6 * max(0.0, drop - 3.5) / 3 + rng.normal(0, .8)
        lab = level_from_score(sc)
        X.append(seq); y.append(lab); snap.append([age, *last[[0, 1, 2, 4, 3]], float(chest), float(sob), 0.0])
    return np.array(X, np.float32), np.array(y), np.array(snap)

def norm(X): return ((X - SCALE) / SPREAD).astype(np.float32)

def history_to_seq(p):
    h = p.history[-T:]
    while len(h) < T: h = [h[0]] + h            # left-pad with the oldest measurement
    return np.array([[m["hr"], m["sbp"], m["spo2"], m["rr"], m["temp"]] for m in h], np.float32)


def sig(x): return 1 / (1 + np.exp(-x))

class GRUNet:
    """Single-layer GRU (hidden H) + softmax head. h' = (1-z)*n + z*h ; n = tanh(xWn + (r*h)Un + bn)."""
    NAMES = ["Wz", "Uz", "bz", "Wr", "Ur", "br", "Wn", "Un", "bn", "Wo", "bo"]
    def __init__(self, H=24, seed=0):
        r = np.random.default_rng(seed); s = lambda a, b: r.normal(0, 1 / np.sqrt(a), (a, b))
        self.H = H
        self.p = dict(Wz=s(5, H), Uz=s(H, H), bz=np.zeros(H), Wr=s(5, H), Ur=s(H, H), br=np.zeros(H),
                      Wn=s(5, H), Un=s(H, H), bn=np.zeros(H), Wo=s(H, 4), bo=np.zeros(4))
    def forward(self, X, keep=False):
        p, B = self.p, X.shape[0]; h = np.zeros((B, self.H)); cache = []
        for t in range(X.shape[1]):
            x = X[:, t]; z = sig(x @ p["Wz"] + h @ p["Uz"] + p["bz"]); r = sig(x @ p["Wr"] + h @ p["Ur"] + p["br"])
            n = np.tanh(x @ p["Wn"] + (r * h) @ p["Un"] + p["bn"]); hn = (1 - z) * n + z * h
            if keep: cache.append((x, h, z, r, n))
            h = hn
        lg = h @ p["Wo"] + p["bo"]; lg -= lg.max(1, keepdims=True); e = np.exp(lg)
        return e / e.sum(1, keepdims=True), h, cache
    def loss_grad(self, X, y, cw):
        p = self.p; pr, hT, cache = self.forward(X, True); B = len(y)
        w = cw[y]; loss = -(w * np.log(pr[np.arange(B), y] + 1e-9)).sum() / w.sum()
        d = pr.copy(); d[np.arange(B), y] -= 1; d *= (w / w.sum())[:, None]
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wo"] = hT.T @ d; g["bo"] = d.sum(0); dh = d @ p["Wo"].T
        for x, h, z, r, n in reversed(cache):
            dn = dh * (1 - z); dz = dh * (h - n); dhp = dh * z
            dnp = dn * (1 - n ** 2); g["Wn"] += x.T @ dnp; g["Un"] += (r * h).T @ dnp; g["bn"] += dnp.sum(0)
            drh = dnp @ p["Un"].T; dr = drh * h; dhp += drh * r
            dzp = dz * z * (1 - z); drp = dr * r * (1 - r)
            g["Wz"] += x.T @ dzp; g["Uz"] += h.T @ dzp; g["bz"] += dzp.sum(0); dhp += dzp @ p["Uz"].T
            g["Wr"] += x.T @ drp; g["Ur"] += h.T @ drp; g["br"] += drp.sum(0); dhp += drp @ p["Ur"].T
            dh = dhp
        return loss, g
    def save(self, path): np.savez(path, **self.p)
    def load(self, path):
        z = np.load(path); self.p = {k: z[k] for k in self.NAMES}; self.H = self.p["Wz"].shape[1]; return self

def train_and_evaluate(outdir="models", seed=1, epochs=35):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    from sklearn.ensemble import RandomForestClassifier
    X, y, snap = gen_sequences(seed=seed)
    idx = np.arange(len(y)); tr, te = train_test_split(idx, test_size=.25, stratify=y, random_state=seed)
    Xt, Xv, yt, yv = norm(X[tr]), norm(X[te]), y[tr], y[te]
    net = GRUNet(seed=seed); cw = 1.0 / np.bincount(yt); cw = cw / cw.sum() * 4
    m = {k: np.zeros_like(v) for k, v in net.p.items()}; v2 = {k: np.zeros_like(v) for k, v in net.p.items()}
    rng = np.random.default_rng(seed); step, hist = 0, []
    for ep in range(epochs):
        perm = rng.permutation(len(tr))
        for i in range(0, len(tr), 64):
            b = perm[i:i + 64]; l, g = net.loss_grad(Xt[b], yt[b], cw); step += 1
            for k in net.p:
                gk = np.clip(g[k], -5, 5); m[k] = .9 * m[k] + .1 * gk; v2[k] = .999 * v2[k] + .001 * gk ** 2
                net.p[k] -= 6e-3 * (m[k] / (1 - .9 ** step)) / (np.sqrt(v2[k] / (1 - .999 ** step)) + 1e-8)
        prv = net.forward(Xv)[0]; vl = float(-np.log(prv[np.arange(len(yv)), yv] + 1e-9).mean())
        hist.append((ep + 1, float(l), vl, float((prv.argmax(1) == yv).mean())))
    pred = net.forward(Xv)[0].argmax(1)
    def met(pr):
        p, r, f, _ = precision_recall_fscore_support(yv, pr, average="macro", zero_division=0)
        return dict(accuracy=accuracy_score(yv, pr), precision_macro=p, recall_macro=r, f1_macro=f,
                    confusion=confusion_matrix(yv, pr).tolist(), recall_critical=float(((pr == 3) & (yv == 3)).sum() / max(1, (yv == 3).sum())))
    rf = RandomForestClassifier(200, class_weight="balanced", random_state=0).fit(snap[tr], y[tr])
    os.makedirs(outdir, exist_ok=True); net.save(f"{outdir}/dl_gru.npz")
    info = dict(gru=met(pred), snapshot_rf_baseline=met(rf.predict(snap[te])), history=hist,
                class_counts=np.bincount(y).tolist(), n_train=len(tr), n_test=len(te))
    json.dump(info, open(f"{outdir}/dl_report.json", "w"), indent=1)
    return info

class DLRiskModel:
    def __init__(self, path="models/dl_gru.npz"): self.net = GRUNet().load(path)
    def predict(self, p):
        pr = self.net.forward(norm(history_to_seq(p))[None])[0][0]
        i = int(pr.argmax()); return LEVELS[i], float(pr[i]), {LEVELS[j]: round(float(q), 3) for j, q in enumerate(pr)}
