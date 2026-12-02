"""Additional uncertainty estimators and a learned-deferral baseline (added after peer feedback; Study 3 and the
post-review analyses of Studies 1-2). None of this is used by the frozen Study 1 / Study 2 pipelines.

  evidential  two-class evidential network (Sensoy et al., 2018): Dirichlet parameters alpha = softplus(logits) + 1,
              p = alpha_1 / S, uncertainty = vacuity 2 / S, trained with the Bayes-risk squared loss and an annealed
              KL regulariser toward the uniform Dirichlet.
  energy      two-logit softmax network; uncertainty = free energy -logsumexp(logits) (Liu et al., 2020).
              (With a single sigmoid output the energy is a function of p alone, so two logits are used.)
  l2d         learned deferral: a three-output network (approve / review / block) trained with the cost-sensitive
              cross-entropy surrogate of Mozannar and Sontag (2020), -sum_j (max_k c_k - c_j) log softmax_j, on the
              per-event action costs. It decides directly; there is no recalibration step.
All three use the same preprocessing, time-ordered early-stopping hold-out and architecture family as the MLP scorer.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.nn import DEV, _split_holdout
from src.models.prep import NanStandardizer


def _net(d_in: int, widths, drop: float, out: int) -> nn.Sequential:
    layers, a = [], d_in
    for b in widths:
        layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(drop)]
        a = b
    layers.append(nn.Linear(a, out))
    return nn.Sequential(*layers).to(DEV)


def _fwd(net, X, chunk: int = 131072):
    return torch.cat([net(X[i:i + chunk]) for i in range(0, X.shape[0], chunk)]) if X.shape[0] > chunk else net(X)


def _kl_uniform(alpha):
    """KL( Dir(alpha) || Dir(1,1) ) for two classes."""
    S = alpha.sum(1)
    return (torch.lgamma(S) - torch.lgamma(alpha).sum(1) - torch.lgamma(torch.tensor(2.0, device=alpha.device))
            + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(S).unsqueeze(1))).sum(1))


def _edl_loss(logits, y, w, anneal):
    alpha = F.softplus(logits) + 1.0
    S = alpha.sum(1, keepdim=True)
    p = alpha / S
    Y = F.one_hot(y, 2).float()
    risk = ((Y - p) ** 2 + p * (1 - p) / (S + 1)).sum(1)
    kl = _kl_uniform(Y + (1 - Y) * alpha)            # evidence for the wrong class is pushed to zero
    return (w * (risk + anneal * kl)).mean()


def _train(net, Xt, tgt, Xh, tgt_h, loss_fn, hp, seed):
    """Minibatch AdamW with early stopping on the time-ordered hold-out. loss_fn(logits, target_rows, epoch_frac)."""
    opt = torch.optim.AdamW(net.parameters(), lr=hp.get("lr", 1e-3), weight_decay=hp.get("wd", 1e-4))
    g = torch.Generator(device="cpu").manual_seed(seed)
    n, bs, epochs = Xt.shape[0], hp.get("bs", 1024), hp.get("epochs", 30)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        net.train()
        frac = min(1.0, ep / max(1, min(10, epochs - 1)))
        order = torch.randperm(n, generator=g).to(DEV)
        for k in range(0, n, bs):
            idx = order[k:k + bs]
            loss = loss_fn(net(Xt[idx]), idx, frac, False)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if Xh is not None:
            net.eval()
            with torch.no_grad():
                vl = float(loss_fn(_fwd(net, Xh), None, 1.0, True))
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {k_: v.detach().clone() for k_, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= hp.get("patience", 5):
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net


def _prep(Xtr, ptr, ytr_for_holdout):
    ho = _split_holdout(ptr, ytr_for_holdout)
    sc = NanStandardizer().fit(Xtr[~ho] if ho.any() else Xtr)
    return ho, sc


def fit_predict_twohead(Xtr, ytr, ptr, Xte, seed: int, hp: dict, kind: str):
    """kind = 'evidential' -> (p, vacuity);  kind = 'energy' -> (p, free energy)."""
    assert kind in ("evidential", "energy")
    torch.manual_seed(seed)
    ho, sc = _prep(Xtr, ptr, ytr)
    Xt = torch.tensor(sc.transform(Xtr[~ho]), device=DEV)
    yt = torch.tensor(ytr[~ho], dtype=torch.long, device=DEV)
    Xh = torch.tensor(sc.transform(Xtr[ho]), device=DEV) if ho.any() else None
    yh = torch.tensor(ytr[ho], dtype=torch.long, device=DEV) if ho.any() else None
    pos = max(float(yt.sum()), 1.0)
    pw = ((len(yt) - pos) / pos) ** hp.get("pos_weight_pow", 0.5)
    wt, wh = 1.0 + (pw - 1.0) * yt.float(), (1.0 + (pw - 1.0) * yh.float()) if yh is not None else None
    net = _net(Xt.shape[1], hp.get("widths", (256, 128)), hp.get("drop", 0.1), 2)

    def loss_fn(logits, idx, frac, hold):
        y_, w_ = (yh, wh) if hold else (yt[idx], wt[idx])
        if kind == "evidential":
            return _edl_loss(logits, y_, w_, frac)
        return (w_ * F.cross_entropy(logits, y_, reduction="none")).mean()

    net = _train(net, Xt, yt, Xh, yh, loss_fn, hp, seed)
    with torch.no_grad():
        lg = _fwd(net, torch.tensor(sc.transform(Xte), device=DEV))
        if kind == "evidential":
            alpha = F.softplus(lg) + 1.0
            S = alpha.sum(1)
            p, u = alpha[:, 1] / S, 2.0 / S
        else:
            p, u = torch.softmax(lg, 1)[:, 1], -torch.logsumexp(lg, 1)
    return p.cpu().numpy().astype(np.float32), u.cpu().numpy().astype(np.float32)


def fit_predict_l2d(Xtr, cost_tr, ytr, ptr, Xte, seed: int, hp: dict):
    """cost_tr: (n, 3) per-event cost of (approve, review, block). Returns the chosen action (0/1/2) for each test row."""
    torch.manual_seed(seed)
    ho, sc = _prep(Xtr, ptr, ytr)
    c = np.asarray(cost_tr, dtype=np.float64)
    w = c.max(1, keepdims=True) - c                       # reward of each action relative to the worst one
    w = (w / max(w[~ho].sum(1).mean(), 1e-12)).astype(np.float32)
    Xt, wt = torch.tensor(sc.transform(Xtr[~ho]), device=DEV), torch.tensor(w[~ho], device=DEV)
    Xh = torch.tensor(sc.transform(Xtr[ho]), device=DEV) if ho.any() else None
    wh = torch.tensor(w[ho], device=DEV) if ho.any() else None
    net = _net(Xt.shape[1], hp.get("widths", (256, 128)), hp.get("drop", 0.1), 3)

    def loss_fn(logits, idx, frac, hold):
        w_ = wh if hold else wt[idx]
        return -(w_ * F.log_softmax(logits, 1)).sum(1).mean()

    net = _train(net, Xt, None, Xh, None, loss_fn, hp, seed)
    with torch.no_grad():
        act = _fwd(net, torch.tensor(sc.transform(Xte), device=DEV)).argmax(1)
    return act.cpu().numpy().astype(np.int8)
