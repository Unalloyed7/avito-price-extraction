import csv
import io
import json
import os
import re
import subprocess
import tempfile
from array import array
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from dataset import group

from . import features, spans


def split(rows):
    groups, buckets = defaultdict(list), defaultdict(list)
    for r in rows:
        groups[group(json.loads(r['payload']))].append(r)
    for key, batch in groups.items():
        buckets[min(r['vertical'] for r in batch)].append(key)

    def order(stage, key):
        return sha256(f'avito-holdout-7251:{stage}:{key}'.encode()).digest()

    for keys in buckets.values():
        left = round(sum(len(groups[k]) for k in keys) / 5)
        fit = []
        for k in sorted(keys, key=lambda k: order('outer', k)):
            if len(groups[k]) <= left:
                left -= len(groups[k])
            else:
                fit.append(k)
        sizes = [0] * 5
        for k in sorted(fit, key=lambda k: (-len(groups[k]), order('inner', k))):
            f = sizes.index(min(sizes))
            sizes[f] += len(groups[k])
            for r in groups[k]:
                r['fold'] = f
    return [r for r in rows if 'fold' in r], [r for r in rows if 'fold' not in r]


def linear(train, test, tmp):
    cpp = Path(__file__).with_name('rank.cpp').resolve()
    subprocess.run(
        [
            os.environ.get('CXX', 'c++'),
            '-O3',
            '-std=c++17',
            '-ffp-contract=off',
            cpp,
            '-o',
            'rank',
        ],
        cwd=tmp,
        check=True,
    )
    with (tmp / 'features.bin').open('wb') as out:
        for rows in (train, test):
            array('I', [len(rows)]).tofile(out)
            for r in rows:
                msgs = json.loads(r['payload'])
                r['messages'] = [
                    (m['side'], spans.REDACT.sub(lambda a: ' ' * len(a[0]), m['text'] or '')) for m in msgs
                ]
                cs, xs = spans.featurize(r)
                r['spans'] = cs
                gold = r.get('target', 'NONE')
                array('I', [r.get('fold', 5), len(cs), gold != 'NONE']).tofile(out)
                for c, x in zip(cs, xs):
                    array('I', [c[-2] == gold, len(x), *x]).tofile(out)
    print('Линейный ранжировщик', flush=True)
    subprocess.run([tmp / 'rank'], cwd=tmp, check=True)
    return np.column_stack(
        [np.fromfile(tmp / f'{stage}.bin', dtype=np.float32) for stage in ('early', 'late')]
    )


EDGE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r'[₽$€]',
        r'[кk]$',
        r'т\.?$',
        r'\s',
        r'\.',
        r',',
        r'\d{3}\s\d{3}',
        r'\d{5,}',
        r'[а-я]{2}',
        r'т\.?\s?р\.?$',
        r'тыс',
        r'руб',
        r'\d[а-я]',
        r'[/-]',
        r'млн',
    )
]


def matrix(rows, scores):
    idx, prices, base, x = map(np.array, zip(*features.aggregate(rows, scores)))
    x = x.astype(np.float32)
    extra = np.hstack([x, features.context(rows, idx, prices, scores)])
    edge = []
    for i, p in zip(idx, prices):
        prev = ''.join(t[-8:] for side, t in rows[i]['messages'] if not side and p in t)[:24]
        edge.append(
            [*(bool(rx.search(p)) for rx in EDGE), len(p), prev.endswith(p), sum(c.isdigit() for c in p)]
        )
    return idx, prices, base, (x, extra, np.hstack([extra, np.array(edge, np.float32)]))


def boost(rows, train, test):
    idx, prices, _, xs = train
    gold = np.array([r['target'] for r in rows])[idx]
    fold = np.array([r['fold'] for r in rows])[idx]
    vert = np.array([r['vertical'] for r in rows])[idx]
    top = np.r_[True, np.diff(idx) > 0]
    nested = np.array([t != 'NONE' and (p in t or t in p) for p, t in zip(prices, gold)])
    models = [
        (top, gold != 'NONE', 275, 5, 0.058, 6.0, 7313, 0.78, 1.45),
        (np.ones(len(idx), bool), prices == gold, 340, 6, 0.060, 6.5, 7928, 0.68, 1.65),
        (nested, prices == gold, 170, 5, 0.072, 4.5, 117, 0.68, None),
    ]
    outputs = []
    for x, xx, params in zip(xs, test[3], models):
        use, target, trees, depth, lr, reg, seed, rsm, weight = params
        if weight:
            w = np.where(vert == 'Services', weight, np.where(vert == 'Realty', 1.2, 1.0))
        out = np.zeros(len(x) + len(xx))
        for f in range(6) if weight else [5]:
            sel = use & (fold != f)
            model = CatBoostClassifier(
                iterations=trees,
                depth=depth,
                learning_rate=lr,
                l2_leaf_reg=reg,
                random_seed=seed,
                rsm=rsm,
                verbose=False,
                thread_count=4,
                allow_writing_files=False,
            )
            model.fit(x[sel], target[sel].astype(int), sample_weight=w[sel] if weight else None)
            pred = model.predict(x[fold == f] if f < 5 else xx, prediction_type='RawFormulaVal')
            if f < 5:
                out[: len(x)][fold == f] = pred
            else:
                out[len(x) :] = pred
        outputs.append(out)
        print(f'CatBoost {len(outputs)}/3', flush=True)
    return outputs


def retrain(archive):
    def read(name):
        data = archive.read(name + '.csv').decode('utf-8-sig')
        return csv.DictReader(io.StringIO(data, newline=''))

    unique = {}
    for r in read('train'):
        unique.setdefault(r['chat_id'], r)
    train, control = split(list(unique.values()))
    test = control + list(read('test'))
    test.extend(r for r in read('val') if r['vertical'] == 'Services')
    for r in test:
        r.pop('target', None)
    print(f'Обучение на {len(train)} диалогах', flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        scores = linear(train, test, Path(tmp))
    n = sum(len(r['spans']) for r in train)
    print('Признаки контекста и границ цен', flush=True)
    a, b = matrix(train, scores[:n]), matrix(test, scores[n:])
    chat, exact, edge = boost(train, a, b)
    idx = np.r_[a[0], b[0] + len(train)]
    prices = np.r_[a[1], b[1]]
    base = np.r_[a[2], b[2]]
    first = np.flatnonzero(np.r_[True, np.diff(idx) > 0])
    conf = 0.5 * exact + 0.25 * np.repeat(chat[first], np.diff(np.r_[first, len(idx)])) + 0.25 * base
    rank = 0.7 * exact + 0.3 * base
    rows = train + test
    result = {r['chat_id']: {} for r in rows}
    for i, p, x, y, z in zip(idx, prices, conf, rank, edge):
        r = rows[i]
        if r['vertical'] == 'Services':
            values = [round(float(x), 6), round(float(y), 6)]
        else:
            values = [float(x), float(y), float(z)]
        result[r['chat_id']][str(p)] = values
    return result
