import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from zipfile import ZipFile

import services
from dataset import load

CUT = {'Goods': 0, 'Transport': -.05, 'Realty': -.7}


def detector(chat):
    ml = chat.ml
    if not ml:
        return 'NONE'
    top = max(ml, key=lambda p: ml[p][1])

    def rank(p):
        _, score, edge = ml[p]
        if p in top or top in p:
            score += .5 * max(-8, min(8, edge - ml[top][2]))
        return score

    best = max(ml, key=rank)
    return best if ml[best][0] >= CUT[chat.vertical] else 'NONE'


def vote(chat):
    def units(p):
        if re.search(r'(?:т\. ?р|млн\. ?р)$', p, re.IGNORECASE) and any(
            not m['side'] and p + '.' in (m['text'] or '') for m in chat.messages
        ):
            return p + '.'
        if re.search(r'\d\s*(?:т|к|руб|тыс|тр|млн)\.$', p, re.IGNORECASE):
            return p[:-1]
        return p

    votes = [units(p) for p in chat.votes]
    cnt = Counter(votes)
    lead = max(cnt.values())
    winners = [p for p in cnt if cnt[p] == lead]
    if len(winners) == 1:
        return winners[0]
    for p in [units(detector(chat)), 'NONE', *reversed(votes)]:
        if cnt[p] == lead:
            return p


def solve(chat, model):
    if chat.vertical == 'Services':
        return services.predict(chat, *model)
    return vote(chat)


def evaluate(chats, model):
    stats = defaultdict(Counter)
    for chat in chats:
        p = solve(chat, model)
        s = stats[chat.vertical]
        s['P'] += p != 'NONE'
        s['T'] += chat.target != 'NONE'
        s['C'] += p != 'NONE' and p == chat.target
    scores = []
    for v, s in sorted(stats.items()):
        f1 = 2 * s['C'] / (s['P'] + s['T'])
        print(f"{v:10}  P={s['P']:3}  T={s['T']:3}  C={s['C']:3}  F1={f1:.5f}")
        scores.append(f1)
    if len(scores) > 1:
        print(f'Macro-F1 = {sum(scores) / len(scores):.5f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', help='Исходный ZIP с тремя CSV')
    parser.add_argument('-o', '--output', default='answer.csv')
    parser.add_argument('--check', action='store_true', help='Оценить контроль и услуги на val')
    parser.add_argument('--retrain', action='store_true', help='Переобучить базовый ML-детектор')
    args = parser.parse_args()
    scores = None
    if args.retrain and os.environ.get('PYTHONHASHSEED') != '7251':
        os.environ['PYTHONHASHSEED'] = '7251'
        os.execv(sys.executable, [sys.executable, *sys.argv])
    with ZipFile(args.data) as data:
        if args.retrain:
            from detector.train import retrain
            scores = retrain(data)
        model = services.train(load(data, 'fit', scores))
        print(f'Порог Services = {model[1]:.2f}')
        if args.check:
            print('Контроль из train')
            evaluate(load(data, 'control', scores), model)
            print('Услуги на val')
            evaluate(load(data, 'val', scores), model)
        test = load(data, 'test', scores)
    rows = [(c.id, solve(c, model)) for c in test]
    with open(args.output, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['chat_id', 'target_price'])
        writer.writerows(rows)
    print(f"{args.output} — {len(rows)} строк, {sum(p != 'NONE' for _, p in rows)} цен")


if __name__ == '__main__':
    main()
