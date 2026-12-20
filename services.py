import math
import re

import numpy as np


def screen(chat):
    peak = max((x[0] for x in chat.ml.values()), default=-99)
    if peak < -5.15:
        return 0
    return 2 if chat.role != 'Z' or peak >= -1.6 else 1


def features(chat):
    a, b = chat.votes
    role, ml = chat.role, chat.ml
    top = max(ml, key=lambda p: ml[p][1], default='NONE')
    peak = max((x[0] for x in ml.values()), default=-99)
    other = max((x[0] for p, x in ml.items() if p != a), default=-8)
    x, y = (ml[p][0] if p in ml else -8 for p in (a, b))
    peak, other, x, y = (max(-6, min(6, v)) for v in (peak, other, x, y))

    offer, ref = role in 'BPNR', role in 'QCFD'
    has_a, has_b = a != 'NONE', b != 'NONE'
    both = has_a and has_b
    same, eq = has_a and a == top, both and a == b
    da, db = (re.sub(r'\D', '', p) for p in (a, b))
    return [
        1, *(role == c for c in 'BPNRSAQCFDUZ'), offer, ref, role in 'SAU',
        peak / 3, x / 3, other / 3, (x - other) / 6, peak > 0, x > 0,
        same, has_a and not same and (top in a or a in top),
        min(6, len(da)) / 5, has_a and bool(re.search(r'[а-яa-z₽$€]', a, re.IGNORECASE)),
        a.isdigit(), a.endswith('.'), bool(re.search(r'[.,]\d', a)),
        da.endswith('00'), da.endswith('000'), math.log1p(len(ml)) / 2,
        peak / 3 * ref, peak / 3 * offer, ref and same, offer and same,
        not has_a, not has_b, eq, both and da == db, has_b and b == top,
        both and b in a, both and a in b, y / 3, y > 0,
        has_b and any(c.isalpha() for c in b), min(6, len(db)) / 5,
        b.endswith('.'), b.isdigit(), offer and eq, ref and has_b, role == 'Z' and has_b,
    ]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def fit(x, y):
    w = np.zeros(x.shape[1])
    reg = np.full(len(w), 1.2)
    reg[0] = 1e-6

    def loss(v):
        z = x @ v
        return (np.logaddexp(0, z) - y * z).sum() + (reg * v * v).sum() / 2

    for _ in range(60):
        p = sigmoid(x @ w)
        g = x.T @ (p - y) + reg * w
        h = x.T @ ((p * (1 - p))[:, None] * x) + np.diag(reg)
        step = np.linalg.solve(h, g)
        if abs(step).max() < 1e-8:
            break
        prev = loss(w)
        while loss(w - step) > prev and abs(step).max() > 1e-10:
            step *= 0.5
        w -= step
    return w


def train(chats):
    x = np.array([features(c) for c in chats], float)
    gold = np.array([c.target for c in chats], object)
    fold = np.array([c.fold for c in chats])
    use = np.array([screen(c) == 2 for c in chats])
    votes = np.array([c.votes for c in chats], object)
    prob = np.full(votes.shape, -1.)
    weights = []
    for j in range(2):
        ok = use & (votes[:, j] != 'NONE')
        y = (votes[:, j] == gold).astype(float)
        for f in range(5):
            tr, va = ok & (fold != f), ok & (fold == f)
            prob[va, j] = sigmoid(x[va] @ fit(x[tr], y[tr]))
        weights.append(fit(x[ok], y[ok]))

    best = votes[np.arange(len(chats)), prob.argmax(axis=1)]
    score = prob.max(axis=1)
    cuts = []
    for f in range(5):
        keep = fold != f
        total = (keep & (gold != 'NONE')).sum()

        def quality(t, keep=keep, total=total):
            take = keep & (score >= t)
            hits = (take & (best == gold)).sum()
            return 2 * hits / (total + take.sum()), -abs(t - .5)

        cuts.append(max((t / 100 for t in range(15, 76, 5)), key=quality))
    return np.array(weights), np.median(cuts)


def predict(chat, weights, cut):
    if screen(chat) < 2:
        return 'NONE'
    p = sigmoid(weights @ features(chat))
    p[np.array(chat.votes) == 'NONE'] = -1
    i = p.argmax()
    return chat.votes[i] if p[i] >= cut else 'NONE'
