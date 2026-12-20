import csv
import io
import json
import re
import unicodedata
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

CACHE = Path(__file__).with_name('cache')


def group(msgs):
    turns = []
    for m in msgs:
        t = unicodedata.normalize('NFKC', m['text'] or '').casefold().replace('ё', 'е')
        t = re.sub(r'<([a-z_]+)-#\d+>', r'<\1>', t)
        turns.append((int(m['side']), ' '.join(t.split())))
    return sha256(json.dumps(turns, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


@dataclass
class Chat:
    id: str
    vertical: str
    messages: list
    ml: dict
    votes: list
    role: str
    fold: int
    target: str | None


def load(archive, part, scores=None):
    with (CACHE / f'{part}.jsonl').open(encoding='utf-8') as f:
        meta = json.loads(next(f))
        raw = archive.read(meta['source'])
        if sha256(raw).hexdigest() != meta['sha256']:
            raise ValueError(f"Файл {meta['source']} не соответствует кэшу моделей")
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline='')))
        chats = []
        for line in f:
            rec = json.loads(line)
            row = rows[rec['i']]
            msgs = json.loads(row['payload'])

            def span(pos, msgs=msgs):
                if pos is None:
                    return 'NONE'
                i, start, end = pos
                if msgs[i]['side']:
                    raise ValueError('Цена из сообщения продавца')
                return msgs[i]['text'][start:end]

            if scores is None:
                ml = {span(pos): values for pos, *values in rec['ml']}
            else:
                buyer = [m['text'] or '' for m in msgs if not m['side']]
                ml = {p: v for p, v in scores[row['chat_id']].items() if any(p in t for t in buyer)}
            votes = [span(pos) for pos in rec['votes']]
            chats.append(Chat(row['chat_id'], row['vertical'], msgs, ml, votes,
                              rec.get('role', ''), rec.get('fold', -1), row.get('target')))
    return chats
