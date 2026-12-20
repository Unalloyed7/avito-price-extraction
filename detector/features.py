import math
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np

from . import spans as e

RULES = {
    label: re.compile(expr, re.IGNORECASE)
    for label, expr in {
        'action': r'\b(?:покупать|приобрест[иь]|куплю|купим|купить|заберу|заберём|возьму|возьмём|отдадите|отдашь|продадите|продашь|заплачу|оплачу|даю)\b',
        'offer': r'\b(?:могу|можем|смогу|сможем|готов[ыа]?|предлагаю|предложить|давайте|давай|согласны?|устроит|устраивает|договоримся|рассмотрите)\b',
        'request': r'(?:\bкакой|\bкакая|\bсколько|поч[её]м|какие цены|за сколько|сколько стои)',
        'budget': r'(?:бюджет|предел|потолок|максимум|сумма|лимит|не более|не больше|в район[ея]|примерно|только|на руках|располагаю|рассчитыва|с деньгами|наскреб|собрал)',
        'decline': r'(?:дороговато|слишком дорого|\bдорого\b|\bдороже\b|\bнет\b|\bне\s+(?:интерес|потян|устра|устро|готов|смогу|куп))',
        'comparison': r'(?:у других|другой вариант|предлагали|предложили|рынок|рыночн|оценка|стоит|в объявлении|видел|наш[её]л|нашла|покупал|покупала|брал|брала)',
        'sell': r'(?:хочу продать|продал[аи]?|продам|продать|прода[её]те|прода[её]тся|продаю|за сколько забер[её]те|выкуп|купите|скуп[киа])',
        'discount': r'(?:скидка|скидку|скинуть|сбросить|снизить|уступить|отнять|минус|убавить|сброс|поторго|торг)',
        'dimension': r'(?:количество|квадрат|\bм2|\bм²|метраж|площад|ширин|длин|высот|\bсм\b|\bмм\b|соток|\bкг\b|штук|штуки|градус|размер|г[оа]д|этаж|квартир|м[ао]д[еэ]л|гб\b|км\b)',
        'schedule': r'(?:числ[оу]|время|когда|час[а-я]*\b|сегодня|завтра|мин[уы]|запис|бронь|январ|февра|апрел|марта|июн[ья]|июл[ья]|август|сентябр|ноябр|декабр)',
        'extra': r'(?:доставк|доплат|обмен|аванс|рассрочк|кредит|ипотек|взнос|с залогом|залог|подар[ок]|предоплат|комисси)',
        'agree': r'\b(?:хорошо|ладно|да|нет|понял[аи]?|согласен|договорились|устраивает)\b',
        'rental': r'(?:сдам|сниму|аренд|сним|снять|сдать|посуточ|сутки|в месяц)',
    }.items()
}
SELL_QUERY = re.compile(
    r'сколько.{0,30}(?:хотите|хочешь|ваш|прод)|минимальн.{0,20}(?:сумм|цен)|ваш.{0,20}(?:цен|сумм)|какая.{0,15}цен',
    re.IGNORECASE,
)
BUY_QUERY = re.compile(
    r'(?:какой|какая|на какой|что по).{0,30}(?:бюджет|сумм)|сколько.{0,35}(?:плат|потрат|готов|дадите|дают|сможете)|бюджет\b',
    re.IGNORECASE,
)


def nlog(n):
    return math.log1p(max(n, 0))


def mask(txt):
    return np.array([int(p.search(txt) is not None) for p in RULES.values()], dtype=float)


WEIGHTS = [5, 2]


def aggregate(rows, scores):
    cs_all = []
    position = 0
    for ind, row in enumerate(rows):
        v, cs = row['vertical'], row['spans']
        msgs = row['messages']
        group = defaultdict(list)
        scored = scores[position : position + len(cs)]
        position += len(cs)
        for i, c in enumerate(cs):
            group[c[-2]].append(i)
        if not group:
            continue
        score_groups = {p: scored[indices].max(axis=0) for p, indices in group.items()}
        base = {
            p: np.average(s, weights=WEIGHTS) + 0.07 * math.log(len(group[p]))
            for p, s in score_groups.items()
        }
        rank = sorted(base, key=base.get, reverse=True)
        amountvals = {p: max(cs[i][-1] for i in iset) for p, iset in group.items()}
        buyer_text = '\n'.join(x for side, x in msgs if not side)
        seller_text = '\n'.join(x for side, x in msgs if side)
        vm = np.eye(4)[e.VOLS.index(v)]
        for ordinal, price in enumerate(rank[:8]):
            ids = group[price]
            indices = sorted(ids, key=lambda i: (np.average(scored[i], weights=WEIGHTS), i), reverse=True)
            j, a, b, _, kind, _, n = cs[indices[0]]
            msg = msgs[j][1]
            prev = '\n'.join(x for side, x in msgs[max(0, j - 3) : j] if side)
            nex = '\n'.join(x for side, x in msgs[j + 1 : j + 4] if side)
            seller_recent = prev + '\n' + nex
            before = msg[max(0, a - 120) : a]
            after = msg[b : b + 120]
            local = before + ' PRICE ' + after
            scores_x = score_groups[price]
            others = [z for z in rank if z != price]
            mx_other = base[others[0]] if others else -10.0
            same_values = [z for z in others if amountvals[z] == n]
            numeric = [z for z in others if amountvals[z] > n]
            m = max(base.values())
            softmax = (
                base[price]
                - m
                - np.log(
                    sum(np.exp(min(0, base[z] - m) / 1.8) for z in rank) + np.exp(-max(-10, min(10, m)) / 1.8)
                )
            )
            mleft = mask(before[-45:])
            mright = mask(after[:45])
            query = mask(prev[-400:])
            reply = mask(nex[:400])
            localmask = mask(local)
            seller_match = bool(
                re.search(r'(?<!\d)' + re.escape(price) + r'(?!\d)', seller_text, re.IGNORECASE)
            )
            base_score = base[price]
            feats = np.concatenate(
                [
                    np.array(
                        [
                            1.0,
                            base_score,
                            base_score**2 / 16,
                            np.clip(mx_other, -10, 10),
                            np.clip(base_score - mx_other, -10, 10),
                            softmax,
                            int(ordinal == 0),
                            min(ordinal, 5),
                            np.std(scores_x),
                            nlog(len(rank)),
                            nlog(len(cs)),
                            nlog(len(indices)),
                            nlog(len(msgs)),
                            j / max(1, len(msgs) - 1),
                            nlog(len(msg)),
                            nlog(a),
                            nlog(len(msg) - b),
                            nlog(n),
                            sum(ch.isdigit() for ch in price),
                            int(kind in e.seen_types),
                            int(kind in ('bare', 'dec', 'group')),
                            int(kind in ('word', 'words')),
                            int(' ' in price),
                            int(re.search(r'\b\d+[.,]\d+\b', price) is not None),
                            int(price.endswith(('.', ':'))),
                            int(price.isdigit()),
                            int(len(price) < 3),
                            int(bool(re.search(r'^\s*[-–—]\s*\d', after))),
                            int(bool(re.search(r'\d\s*[-–—]\s*$', before))),
                            int(bool(re.search(r'(?:\d|PRICE)[:\/]\d', price))),
                            int(b and msg[b : b + 1].isalpha()),
                            int(a > 0 and msg[a - 1].isalpha()),
                            int(bool(re.search(r'^\W*[%]|^\W*р?\s*/', after))),
                            int(len(msg.strip(' ?.')) <= len(price) + 1),
                            int(msg.endswith('?')),
                            int(seller_match),
                            int(bool(BUY_QUERY.search(prev))),
                            int(bool(SELL_QUERY.search(prev))),
                            int(bool(BUY_QUERY.search(seller_recent))),
                            int(bool(SELL_QUERY.search(seller_recent))),
                            nlog(len(same_values)),
                            max([base[z] for z in same_values], default=-10.0) - base_score,
                            nlog(len(numeric)),
                            max([base[z] for z in numeric], default=-10.0) - base_score,
                            np.clip(nlog(n) - nlog(max(amountvals.values())), -12, 0),
                            int('за ' + price in msg.lower()),
                            int('торг' in msg.lower()),
                            int('?' in local),
                        ]
                    ),
                    scores_x,
                    vm,
                    vm * base_score,
                    vm * np.clip(base_score - mx_other, -10, 10),
                    mleft,
                    mright,
                    query,
                    reply,
                    mask(seller_text),
                    mask(buyer_text),
                    localmask,
                    localmask * int(v == 'Services'),
                    localmask * int(v == 'Realty'),
                ]
            )
            cs_all.append((ind, price, base_score, feats))
    return cs_all


CUES = tuple(
    re.compile(t, re.IGNORECASE)
    for t in (
        r'есть (?:ли )?вариант|можно|возможн|получится|сможе|реально',
        r'взя[лт]|забер|забра|приобрест|беру|куп[ил]|оформлю|закажу|отдад|отдашь|продад|продашь',
        r'давай|соглас|устроит|устраива|договор|по рукам|сделк|навстречу',
        r'хотел|планир|рассчитыв|расчит|расчет|расчёт|надеял|ориентир|думал|примерно',
        r'предлаг|предлож[иу]|готов|могу|можем|смогу|хочу|хотим',
        r'\bда[мю]\b|отдам|отдаю|могу (?:дать|отдать)|оплачу|заплачу|переведу',
        r'объявлен|указан|написан|в описан|висел|стоял|в профиле|у вас цена',
        r'сниж|скид|скин|сбро|сбив|дешевле|уступ|торг|подвин|минус',
        r'бюджет|укладыв|уложи|на сумму|по деньгам|в пределах|на руках|располага|собрал|ого хват|вложиться',
        r'максимум|потолок|выше|больше|не более|не дороже|до скольк|край|предел',
        r'други[хем]|уже наш|договорил[аи]|предложили|озвучили|насчитал|готовы сделать|наш[её]л|выставил|другом месте|уже заказ',
        r'стоит|стоило|стоил[аи]|цены|оценк|рыно[кч]|оцени|ценник|в среднем|продаются|продают',
        r'дорог|не по[дт]|не устро|не интересно|не готов|не смо[гж]|не могу|нет таких|не хват|дешевле|перебор',
        r'\b(?:нет|неа|откажусь|отказ|увы|мал[оа]|смешно|не получится|не отдам|не продам|не пойдет|не пойдёт)\b',
        r'\b(?:да|ок|хорошо|ладно|приезжайте|забирай|согласен|готов|договорились|решено|напишите|позвоните)\b',
        r'на как\w+ (?:сумм|бюджет)|како\w+ бюджет|что по цен|цен[аеу] (?:какая|хотите)|сколько (?:вы )?(?:хот|готов|да[её]те|предлага|плат|планир|можете)|ваш[аи]? (?:цен|предлож|сумм)|предложите|на сколько рассчитыв|ваши пожелани',
        r'в какую (?:цен|стоим)|цен[ау] (?:подскаж|скаж|какая)|поч[её]м|какая (?:будет )?(?:стоим|цен)|сколько|скок[ао]?\b|\bцена\s*\?',
        r'выкуп|скуп|хочу продать|сколько дадите|за сколько (?:возьм|забер|купите)|купите у|есть на продаж|продам|продаю|могу продать|интересно\?|возьмете|отдаю|за сколько примете',
        r'обмен|бартер|доплат|поменя|махне|меняю|взамен|трейд|разниц',
        r'доставк|доставит|пересылк|курьер|отправи|сдэк|почт|транспортн',
        r'взнос|платеж|платёж|рассроч|ипотек|кредит|комисси|задаток|залог|предоплат|долг|остальное|ежемесячно',
        r'час|недел|минут|сутки|месяц|сегодня|завтра|вечером|с утра|вчера|врем[яе]|дней|срок',
        r'бюджет на услугу|подробности|задача составлена|когда нужна услуга|когда выполнить',
        r'кв\b|квадрат|метр|соток|погон|площад|этаж|\bсм\b|размер|человек|штук|вес|\bкг\b|\bмм\b|комнат|километр|\bкм\b|диаметр',
        r'серви[сз]|работ[аыу]|исполнитель|заказ|поездк|сеанс|услуг|сдела|аренд|установ|тариф|сборк|ремонт',
        r'машин|пробег|авто|кузов|мотор|кол[её]с|посмотрел|дтп|автотек|состоян|собственник|комплект|год|окрас|вложени',
        r'прие[дз]|встреч|приед|набер|заед|брон|запис|посмотр|привез|сегодня|завтра|осмотр',
        r'налич|налом|налик|перевод|безнал|деньг|карточк|на карту|оплат',
        r'сним|сда[тдёе]|аренд|жил[ьо]|жить|квартир|дом|коммунал|сч[её]тчик|снять|засел|проживан',
        r'\bдороже\b|\bменьше\b|\bмного\b|на самом деле|не стоит|дороговато|не потяну|много за|смысл',
    )
)


@lru_cache(maxsize=60000)
def cues(t):
    return [int(bool(rx.search(t))) for rx in CUES]


def context(rows, idx, prices, scores):
    result = []
    cursor = 0
    score_start = 0
    for i, r in enumerate(rows):
        cs = r['spans']
        if not cs:
            continue
        msgs = r['messages']
        buyer = ' '.join(s for side, s in msgs if not side)
        seller = ' '.join(s for side, s in msgs if side)
        scores_i = np.average(scores[score_start : score_start + len(cs)], weights=WEIGHTS, axis=1)
        score_start += len(cs)
        byprice = {}
        for k, c in enumerate(cs):
            if c[-2] not in byprice or scores_i[k] > scores_i[byprice[c[-2]]]:
                byprice[c[-2]] = k
        num_turns = {c[0] for c in cs}
        while cursor < len(prices) and idx[cursor] == i:
            price = prices[cursor]
            idc = byprice[price]
            turn, a, b, _, _, p, n = cs[idc]
            msg = msgs[turn][1]
            pre = msg[:a]
            post = msg[b:]
            left = pre[-70:]
            right = post[:70]
            before = ' '.join(t for s, t in msgs[max(0, turn - 4) : turn] if s)
            after = ' '.join(t for s, t in msgs[turn + 1 : turn + 5] if s)
            previous = ' '.join(t for s, t in msgs[max(0, turn - 4) : turn] if not s)
            following = ' '.join(t for s, t in msgs[turn + 1 : turn + 5] if not s)
            fs = []
            for txt in (
                left,
                right,
                before[-190:],
                after[:190],
                previous[-135:],
                following[:135],
                buyer,
                seller,
            ):
                fs += cues(txt)
            for pattern, txt in [
                (r'\bза\W*$', left),
                (r'\bдо\W*$', left),
                (r'\bна\W*$', left),
                (r'(?:готов|бюджет|хотел|смогу|предложу|могу|давайте)\W*$', left),
                (r'\bот\W*$', left),
                (r'\bпо\W*$', left),
                (r'(?:дал|купил|взял|продал|брал|покупал)[аи]?\s*(?:за)?\s*$', left),
                (r'^\W*(?:готов|смогу|предложу|могу|дам|даю|заберу|отдадите|договоримся|устроит)', right),
                (r'\d+[.,]?\d*\s*[-–—/]\s*$', left),
                (r'^\s*[-–—/]\s*\d+', right),
                (r'\bна\s+услугу\s+до\W*$', left),
                (r'^\s*[?]', right),
                (r'^\s*(?:\+|с |за |в месяц|в сутки|за час)', right),
                (r'^\s*(?:год|час|х\b|км|%|см|мм|дн|лет|кв|штук|шт\b|чел|метр|[a-z])', right),
                (r'^\s*(?:тыс|мил|руб|₽|т\b|к\b|р\b|млн)', right),
                (r'^\d{1,2}[:.]\d{2}$', p),
                (r'(?:руб|₽|тыс|милл|млн|лям|тр|[ктр]\.?$)', p),
                (r'\d+\s*(?:тыс|млн|руб|₽|[крт]\b)', before),
                (r'\d+\s*(?:тыс|млн|руб|₽|[крт]\b)', after),
                (r'(?<!\d)' + re.escape(p) + r'(?!\d)', before),
                (r'(?<!\d)' + re.escape(p) + r'(?!\d)', after),
            ]:
                fs.append(int(bool(re.search(pattern, txt, re.IGNORECASE))))
            fs.extend(
                [
                    turn,
                    len(msgs) - 1 - turn,
                    len(num_turns),
                    turn == max(num_turns),
                    turn == min(num_turns),
                    len(re.findall(r'\d+', pre)),
                    len(re.findall(r'\d+', post)),
                    len(re.findall(r'\d+', before)),
                    len(re.findall(r'\d+', after)),
                    len(pre.split()),
                    len(post.split()),
                    len(p),
                    len(buyer),
                    len(seller),
                    sum(c.isalpha() for c in p),
                    p.count('.'),
                    p.count(','),
                    len(p) > 0 and p[0].isalpha(),
                    len(msg) == len(p),
                    len(msg.strip('?.! ')) == len(p),
                    n > 0 and n % 100 == 0,
                    n > 0 and n % 1000 == 0,
                    sum(1 for c in cs if c[0] == turn and c[1] == a and c[2] > b),
                ]
            )
            groups = [[] for _ in range(6)]
            for score, c in zip(scores_i, cs):
                if c[-2] == p:
                    continue
                j, pos, value = c[0], c[1], c[-1]
                flags = j > turn, j < turn, j == turn and pos == a, value > n, value < n, value == n
                for bucket, ok in zip(groups, flags):
                    if ok:
                        bucket.append(score)
            for vals in groups:
                fs.extend([len(vals), max(vals, default=-15.0)])
            result.append(fs)
            cursor += 1
    return np.asarray(result, dtype=np.float32)
