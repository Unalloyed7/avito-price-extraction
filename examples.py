import argparse
import json
import math
import re
from collections import Counter, defaultdict
from zipfile import ZipFile

from dataset import group, load
from services import screen


def context(chat):
    msgs = chat.messages
    price = chat.votes[0] if chat.role != 'Z' else max(chat.ml, key=lambda p: chat.ml[p][1])
    buyer = [j for j, m in enumerate(msgs) if not m['side']]
    i = next((j for j in reversed(buyer) if price in (msgs[j]['text'] or '')), buyer[0])
    t = msgs[i]['text'] or ''
    pos = max(0, t.find(price))
    prev = next((m['text'] or '' for m in reversed(msgs[:i]) if m['side']), '')
    after = next((m['text'] or '' for m in msgs[i + 1:] if m['side']), '')
    return 'П ' + prev[-90:] + ' Б ' + t[max(0, pos - 100):pos + 110] + ' П ' + after[:65]


def terms(text):
    t = re.sub(r'<[^<>]{1,60}>|\\u[0-9a-f]{4}', ' ', text.casefold()).replace('ё', 'е')
    t = ' '.join(re.sub(r'\d+(?:[.,]\d+)?', '#', t).split())
    words = {'w' + w for w in re.findall(r'[а-яa-z#]+|\?', t)}
    return words | {'c' + t[i:i + 4] for i in range(len(t) - 3)}


def neighbors(train, queries):
    docs = [terms(context(c)) for c in train]
    freq = Counter(w for d in docs for w in d)
    idf = {w: 1 + math.log((len(train) + 1) / (n + 1)) for w, n in freq.items() if n >= 2}
    index = defaultdict(list)
    groups = [group(c.messages) for c in train]
    for i, d in enumerate(docs):
        norm = math.sqrt(sum(idf.get(w, 0) ** 2 for w in sorted(d)))
        for w in d & idf.keys():
            index[w].append((i, idf[w] ** 2 / norm))

    for chat in queries:
        scores = [0.] * len(train)
        for w in sorted(terms(context(chat))):
            for i, weight in index.get(w, ()):
                scores[i] += weight
        seen = {group(chat.messages)}
        result = []
        for i in sorted(range(len(train)), key=scores.__getitem__, reverse=True):
            if groups[i] in seen or train[i].fold == chat.fold:
                continue
            seen.add(groups[i])
            result.append(train[i])
            if len(result) == 2:
                break
        yield result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data')
    parser.add_argument('stage', choices=['roles', 'price'])
    parser.add_argument('--part', choices=['fit', 'control', 'val', 'test'], default='test')
    args = parser.parse_args()
    with ZipFile(args.data) as data:
        rows = [c for c in load(data, args.part) if c.vertical == 'Services']
        if args.stage == 'roles':
            queries = [c for c in rows if screen(c)]
            examples = [[]] * len(queries)
        else:
            queries = [c for c in rows if screen(c) == 2]
            train = [c for c in load(data, 'fit') if screen(c) == 2]
            examples = neighbors(train, queries)
    for i, (c, refs) in enumerate(zip(queries, examples), 1):
        msgs = [('П ' if m['side'] else 'Б ') + (m['text'] or '') for m in c.messages]
        obj = {'Примеры': [[context(r), r.target] for r in refs], 'Чат': msgs} if refs else msgs
        print(i, json.dumps(obj, ensure_ascii=False))


if __name__ == '__main__':
    main()
