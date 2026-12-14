"""Train on de-duplicated image-caption pairs. Test labels are used only for reporting."""

import json
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss
from sklearn.linear_model import LogisticRegression

from .encode import ROOT, CACHE, CLASSES, softmax
from .model import predict


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.txt = nn.Linear(515, 48)
        self.img = nn.Linear(512, 48)
        self.gate = nn.Linear(48, 1)
        self.decision = nn.Linear(48, 5)
        self.drop = nn.Dropout(0.3)

    def forward(self, x, mask):
        t = torch.cat([10 * x[:, :512], 2 * x[:, 1024:]], 1)
        h = torch.stack([self.txt(t), self.img(10 * x[:, 512:1024])], 1).tanh()
        a = self.gate(h).squeeze(-1).masked_fill(~mask, -1e8).softmax(-1)
        return self.decision(self.drop((a.unsqueeze(-1) * h).sum(1))), a


def splits():
    used_img, used_text = set(), set()
    for part, count in [("train", 2), ("validation", 1), ("test", 1)]:
        files = sorted(CACHE.glob(part + "-*.npz"))
        if len(files) != count:
            raise RuntimeError("Run python -m prism.extract on all four shards first.")
        arrays = [dict(np.load(p, allow_pickle=False)) for p in files]
        data = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
        keep = []
        for i, (im, tx) in enumerate(zip(data["image"], data["caption"])):
            if im in used_img or tx in used_text:
                continue
            used_img.add(im)
            used_text.add(tx)
            keep.append(i)
        yield tuple(torch.from_numpy(data[k][keep]) for k in ("x", "y", "sar"))


def fit(train, val):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x, y, s = train
    vx, vy, vs = val
    net = Attention()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)

    def loss(labels):
        w = torch.bincount(labels).float().pow(-0.94)
        return nn.CrossEntropyLoss(weight=w / w.sum(), label_smoothing=0.015)

    sentiment, sarcasm = loss(y), loss(s)
    best = -1
    history = []
    for epoch in range(22):
        net.train()
        for idx in torch.randperm(len(x)).split(96):
            r = torch.rand(len(idx))
            mask = torch.stack([r > 0.15, r < 0.85], 1)
            logits, _ = net(x[idx], mask)
            l = sentiment(logits[:, :3], y[idx]) + 0.55 * sarcasm(logits[:, 3:], s[idx])
            opt.zero_grad()
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v, _ = net(vx, torch.ones(len(vx), 2, dtype=torch.bool))
            m = f1_score(vy, v[:, :3].argmax(1), average="macro")
            a = f1_score(vs, v[:, 3:].argmax(1), average="macro")
            history.append([epoch + 1, m, a])
            if m + 0.35 * a > best:
                best = m + 0.35 * a
                chosen = deepcopy(net.state_dict())
                pick = epoch + 1
    net.load_state_dict(chosen)
    with torch.no_grad():
        v, _ = net(vx, torch.ones(len(vx), 2, dtype=torch.bool))
        v = v.numpy()

    def tune(logits, y):
        return min(
            np.geomspace(0.5, 5, 61), key=lambda t: log_loss(y, softmax(logits / t))
        )

    temp = np.asarray([tune(v[:, :3], vy), tune(v[:, 3:], vs)], dtype="float32")
    return (
        net,
        {**{k: v.numpy() for k, v in chosen.items()}, "temperature": temp},
        history,
        pick,
    )


def stats(y, p):
    h = p.argmax(1)
    return dict(
        accuracy=accuracy_score(y, h),
        macro=f1_score(y, h, average="macro"),
        matrix=confusion_matrix(y, h).tolist(),
        loss=log_loss(y, p),
        f1=[float(v) for v in f1_score(y, h, average=None)],
    )


def main():
    train, val, test = list(splits())
    net, params, hist, pick = fit(train, val)
    x, y, s = [z.numpy() for z in test]
    metrics = {}
    base = np.bincount(train[1].numpy()) / len(train[1])
    metrics["Class prior"] = stats(y, np.tile(base, (len(x), 1)))
    for label, cols in [
        ("Text probe", np.r_[0:512, 1024:1027]),
        ("Image probe", np.r_[512:1024]),
        ("Early fusion", np.arange(1027)),
    ]:
        lr = LogisticRegression(C=1, class_weight="balanced", max_iter=1000).fit(
            train[0].numpy()[:, cols], train[1]
        )
        metrics[label] = stats(y, lr.predict_proba(x[:, cols]))
    for label, mask in [
        ("Text only", (True, False)),
        ("Image only", (False, True)),
        ("Attention fusion", (True, True)),
    ]:
        p, q, w = predict(x, params, mask)
        with torch.no_grad():
            logits, a = net(test[0], torch.tensor(mask))
        np.testing.assert_allclose(a.numpy(), w, atol=2e-6)
        np.testing.assert_allclose(
            softmax(logits.numpy()[:, :3] / params["temperature"][0]), p, atol=2e-6
        )
        np.testing.assert_allclose(
            softmax(logits.numpy()[:, 3:] / params["temperature"][1]), q, atol=2e-6
        )
        metrics[label] = stats(y, p)
    prior = np.bincount(train[2].numpy()) / len(train[2])
    report = dict(
        seed=42,
        classes=CLASSES,
        counts=[len(z[1]) for z in (train, val, test)],
        distribution=[np.bincount(z[1].numpy()).tolist() for z in (train, val, test)],
        epoch=pick,
        history=hist,
        temperature=params["temperature"].tolist(),
        models=metrics,
        sarcasm=stats(s, q),
        sarcasm_prior=stats(s, np.tile(prior, (len(x), 1))),
    )
    out = ROOT / "artifacts"
    np.savez_compressed(out / "fusion.npz", **params)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print("Sizes", report["counts"], "selected epoch", pick)
    for label, value in metrics.items():
        print(label, value["macro"], value["accuracy"])
    print("sarcasm", report["sarcasm"])


if __name__ == "__main__":
    main()
