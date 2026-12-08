"""5-fold stratified cross-validation (mean +/- std of macro-F1) for the ML models and the GRU -> results/cross_validation.json"""
import json, numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from agent.ml import gen_snapshot_dataset, model_zoo
from agent.dl import gen_sequences, norm, GRUNet

def cv_ml():
    X, y = gen_snapshot_dataset(); out = {}
    for name in model_zoo():
        f1s, accs = [], []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            m = model_zoo()[name].fit(X[tr], y[tr]); p = m.predict(X[te])
            f1s.append(f1_score(y[te], p, average="macro")); accs.append(accuracy_score(y[te], p))
        out[name] = dict(f1_mean=float(np.mean(f1s)), f1_std=float(np.std(f1s)), acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)))
    return out

def cv_gru(epochs=35):
    X, y, _ = gen_sequences(); X = norm(X); f1s, accs = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        net = GRUNet(seed=1); cw = 1.0 / np.bincount(y[tr], minlength=4); cw = cw / cw.sum() * 4
        m = {k: np.zeros_like(v) for k, v in net.p.items()}; v2 = {k: np.zeros_like(v) for k, v in net.p.items()}
        rng = np.random.default_rng(1); step = 0
        for _ in range(epochs):
            perm = rng.permutation(len(tr))
            for i in range(0, len(tr), 64):
                b = tr[perm[i:i + 64]]; _, g = net.loss_grad(X[b], y[b], cw); step += 1
                for k in net.p:
                    gk = np.clip(g[k], -5, 5); m[k] = .9 * m[k] + .1 * gk; v2[k] = .999 * v2[k] + .001 * gk ** 2
                    net.p[k] -= 6e-3 * (m[k] / (1 - .9 ** step)) / (np.sqrt(v2[k] / (1 - .999 ** step)) + 1e-8)
        p = net.forward(X[te])[0].argmax(1); f1s.append(f1_score(y[te], p, average="macro")); accs.append(accuracy_score(y[te], p))
    return dict(f1_mean=float(np.mean(f1s)), f1_std=float(np.std(f1s)), acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)))

if __name__ == "__main__":
    r = dict(ml=cv_ml(), gru=cv_gru()); json.dump(r, open("results/cross_validation.json", "w"), indent=1)
    for k, v in r["ml"].items(): print(f"{k:20s} F1 {v['f1_mean']:.3f} +/- {v['f1_std']:.3f}  acc {v['acc_mean']:.3f}")
    print("GRU", {k: round(v, 3) for k, v in r["gru"].items()})
