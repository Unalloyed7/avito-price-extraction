import bisect
import math
import re
from functools import lru_cache

SIZE = 1 << 21
DIG = re.compile(r'(?<!\d)\d+')
SPACE = r'[ \t\u00a0\u202f]'
NUM = re.compile(rf'\d+(?:(?:{SPACE}*[.,:’\x27]{SPACE}*\d+)|(?:{SPACE}+\d{{3}}(?!\d))){{0,4}}')
CURRENCY = (
    r'(?:руб(?:лей|ля|ль|ле)?|р(?:уб)?|рэ|доллар(?:ов|а)?|usd|eur|евро|дирхам(?:ов)?)(?![а-яa-zё])|[₽$€]'
)
THOU = r'(?:тысяч(?:ами|ах|и|у|е)?|тыщ(?:и|у)?|тысч|тыщи?|тысь|тыс|тысеч|тисич|тисяч|тырым|тиш|ть|тыр|тсч|тис|тым|тыч|штук(?:и)?|сот(?:ен|ни)?|тч|т\.?(?:[ \t\u00a0]*р)?|[кk]|ку|косар(?:ей|я)?|ты|ток|хазор)(?![а-яa-zё])'
MILL = r'(?:миллион(?:ов|а)?|милион(?:ов|а)?|лимон(?:ов|а)?|лям(?:ов|а|чик)?|млн|мил|мл|м|л|кк|м\.л\.н|м\.л|миль|мр)(?![а-яa-zё])'
CUR = re.compile(rf'{SPACE}*(?:\.{SPACE}*)?(?:{CURRENCY})', re.IGNORECASE)
KILO = re.compile(rf'{SPACE}*(?:[-.,]{SPACE}*)?(?:{THOU})', re.IGNORECASE)
MEGA = re.compile(rf'{SPACE}*(?:\.{SPACE}*)?(?:{MILL})', re.IGNORECASE)
COMPOUND = re.compile(rf'{SPACE}*\d+(?:[.,]\d+)?')
TAIL = re.compile(
    rf'{SPACE}*(?:(?:\+{SPACE}*(?:сч[её]тчики|коммуналка|ку))|(?:с{SPACE}+(?:ку|ндс))|(?:ежемесячный|максимум|потолок|нал|креди|тыс|лур|рт|ооо|десятка)(?!\w)|(?:/?{SPACE}*(?:в{SPACE}+)?(?:месяц(?:а|ев)?|мес|час|сутки)(?!\w))|(?:за{SPACE}+(?:квадрат|куб|человека))|[о@]|\+\-)',
    re.IGNORECASE,
)
PREFIX = re.compile(r'[$₽€]\s*$')
WVALUES = {}
for scale, start, words in [
    (1, 0, ('ноль один|одну|одна|единичку два|две|двух три|трех|трёх четыре пять|пятёрку|пятерку '
           'шесть семь восемь девять десять|десятку одиннадцать двенадцать тринадцать четырнадцать '
           'пятнадцать шестнадцать семнадцать восемнадцать девятнадцать')),
    (10, 2, 'двадцать тридцать сорок пятьдесят|пятьсят|полтинник шестьдесят семьдесят восемьдесят девяносто'),
    (100, 1, 'сто|сотка|сотку двести|двухсот триста|трёхсот|трехсот четыреста пятьсот шестьсот семьсот восемьсот девятьсот'),
    (1000, 1, 'тыс|тысяч|тысяча|тысячи|тысячу|тысяче|тыщу|тыщи'),
    (1000000, 1, 'миллион|миллиона|миллионов|милион|мильон|лимон|млн|лям|ляма|лямов|лямон'),
]:
    for i, forms in enumerate(words.split(), start):
        WVALUES.update(dict.fromkeys(forms.split('|'), i * scale))
WVALUES.update(
    {
        'полтора': 1.5,
        'мил': 1000000,
        'полцены': 0.5,
        'полмиллиона': 500000,
        'двестиписят': 250,
        'пару': 2,
        'сотен': 100,
    }
)
WORD_AMOUNT = re.compile(
    r'(?<![а-яёa-z0-9])(?:' + '|'.join(sorted(WVALUES, key=len, reverse=True)) + r')(?![а-яёa-z0-9])',
    re.IGNORECASE,
)
RANGE = re.compile(r'^\s*(?:[-–—−~]|до|или)\s*$', re.IGNORECASE)
TOKEN = re.compile(r'[а-яёa-z]+|\d+|[#<>?!.,:%/₽+\-–—−$€=\n\\]', re.IGNORECASE)
REDACT = re.compile(r'<[A-Z_\-0-9#]+>|\\u[0-9a-f]{4}', re.IGNORECASE)
CLAUSE = re.compile(r'[!?\n;]|(?<!\d)\.(?!\d)|(?<=\d)\.(?!\d)|(?:,(?!\d))')
CLEAN = re.compile(r'\d+')
ENDINGS = re.compile(
    r'(?:иями|ями|ыми|ами|ыми|ового|его|ого|ому|ему|овать|овать|ить|ать|ять|ете|ёте|ите|ешь|ишь|ной|ный|ная|ные|ное|ую|ая|ия|ий|ие|ые|ом|ем|ой|ам|ям|ах|ях|ов|ев|ы|а|у|е|о|и|ь)$'
)
OFFER_CUES = {
    key: (re.compile(before, re.IGNORECASE), re.compile(after, re.IGNORECASE))
    for key, before, after in [
        ('for', r'\bза\W*$', r'^\s*(?:за\b|и\s+заб)'),
        ('to', r'\b(?:до|в|на|по)\s*$', r'^\s*(?:макс|потолок|бюджет)'),
        (
            'buyer_limit',
            r'(?:бюджет|преде[л|н]|максимум|потолок|рассчитыва\w*|располага\w*|на\s+руках|у\s+(?:меня|нас)|где-то\s+до|примерно\s+до)[\s:\w,]{0,40}$',
            r'^[\s+?!.,-]{0,9}(?:максимум|налич|налом|на руках|бюджет|деньги\s+на)',
        ),
        (
            'canpay',
            r'(?:могу|готов[ыа]?|хочу|давайте|предлож[уа]|соглас[еы])(?:\s+[а-яё]+){0,5}\W*$',
            r'^\W*(?:готов|могу отдать|могу дать|могу предложить|могу заплатить|сможем|давайте|договоримся|устроит)',
        ),
        (
            'purchase',
            r'(?:куп[ли]|заб[реё]|возьм|плат|приобр|сним|сн[яеё]|отдад|отда[лмшь]|продад|прод[ао])\w*(?:\s+[а-яё]+){0,4}\W*$',
            r'^\W*(?:куп\w*|заб\w*|отда[деш]\w*|прод\w*|рассмотр\w*|догов\w*|возьм\w*|уступ\w*|сним\w*|устро\w*|смож\w*)',
        ),
        (
            'rejected',
            r'(?:не\s+(?:возьм|заб|плат|куп|подход|буд|готов|смог)|дорог|хотит[е]?)[^.,!?;]{0,40}$',
            r'^[^!?\n;]{0,15}\b(?:не\s+(?:подход|буду|смог|готов|потян|интерес|куп|возьм)|дорого|многовато|дороговато|дороже)',
        ),
        (
            'compared',
            r'(?:предлагал[иа]?|озвучил[иа]?|стоит|стоил[аои]?|видел[а]?|цена\s+у|выставл\w*|объявлени\w*)[\sа-яё]{0,28}$',
            r'^\W*(?:в объявлении|указано|было|стоит|стоил|предлагали|доставка|просят|пишут)',
        ),
        (
            'off',
            r'(?:скид\w*|скин\w*|сброс\w*|уступ\w*|подвин\w*|сниз\w*|убав\w*)\s+на\s*$',
            r'^\W*(?:скид\w*|скин\w*|сброс\w*|добав\w*|допла\w*|минус)',
        ),
        (
            'measure',
            r'(?:рост|вес|длин\w*|ширин\w*|штук\w*|размер\w*|ул|улица|этаж|квартир[аыу]|телефон|адрес|номер|модель)\W*$',
            r'^\W*(?:%|лет\b|год[ау]?\b|сантим|мм\b|см\b|штук\w*|кг\b|км\b|метров\b|этаж\b|м2\b|комнат\w*|числа\b|минут\w*|мая\b|июня\b|июля\b|августа\b|марта\b|апреля\b|февраля\b|декабря\b|января\b)',
        ),
        (
            'askprice',
            r'(?:скольк|какая\s+цен|за\s+скок|за\s+скольк|какая\s+стои)[^!?.;\n]{0,38}$',
            r'^\W*(?:стоит|стоило|это цена|цена)',
        ),
        (
            'rent',
            r'(?:сним|аренд|сня|сда|съ[её]м|месяц)[^!?.;\n]{0,28}$',
            r'^\W*(?:в месяц|\+\s*(?:сч[её]т|ку|коммун)|в сутки|помесяч)',
        ),
        (
            'delivery',
            r'(?:достав\w*|пересыл\w*|отправ\w*)[\sа-яё]{0,17}$',
            r'^\W*(?:за достав|комиссия|доставка|пересыл)',
        ),
        (
            'counter',
            r'(?:не\s+вам\s+не\s+мне|ни\s+вам\s+ни\s+мне|давай\w*|предлагаю)[\s!?.,:]{0,6}$',
            r'^[\s!?.,:]{0,6}(?:не\s+(?:вам|тебе)\s+не\s+мне|ни\s+(?:вам|тебе)\s+ни\s+мне)',
        ),
    ]
}
VOLS = ['Goods', 'Transport', 'Realty', 'Services']
PATTERNS = {
    name: re.compile(p, re.IGNORECASE)
    for name, p in {
        'buy': r'заб[еёо]р|забра|куп[люи]|покуп[к|а]|вз[яеё]|возьм|беру|приобр',
        'give': r'отдад|отда[лмтю]|продад|прод[ао]|уступ|пойд[её]т',
        'deal': r'договор|соглас|устро|рассмотр|интересу|вариант|под[оа]й|подума',
        'limit': r'макси|бюдж|потол|лимит|край|на руках|располага|придел|предел|имеетс',
        'cash': r'деньг|налич|налом|нал\b|опла|бан\w* перевод',
        'price': r'цен[ауыей]|стоим|просит[е]?|скольк|торг',
        'contrast': r'не\s+(?:мог|готов|возьм|куп|устро|подход|буд|выше)|дорого|дешев|многовато|перебор|дороговато|смысл',
        'reference': r'сто[ия]|цен[ауыей]|написано|на сайте|в объявл|в магаз|прода[её]тся|покупал|покупали|видел|продают',
        'accept': r'устраива|подход|соглас[е н]|договорились|хорошо|ладно|окей|давайте|готов',
        'discount': r'ски[дн]|скину|сброс|убав|сниз|пониз|на сколько|насколько|подвин|минус',
        'exchange': r'обмен|допла|добав|взаим|trade|трейд|разниц',
        'shipping': r'достав|пересыл|отправ|сдэк|почт|самовывоз',
        'rental': r'сда[её]|сда[тч]|аренд|сня[тл]|сним|съ[её]м',
        'travel': r'подъ[её]|приед|прие[зх]|подой|сегод|завтр|встреч|привез|забер',
        'negative': r'\bнет\b|\bникак\b|\bневозмож|не\s+(?:подход|устра|договор|рассмотр|готов|смогу|отдам|интерес)|\bминимум\b',
        'offer': r'предлож|предлага|могу|могли|может|можно|давай|готов|буду|смож|возмож|только',
        'measure': r'кило|грам|дюйм|сантим|[кcс]м\b|мм\b|\bгб|\bмб|\bкг|км\b|\bм2\b|квадрат|кв\.|га\b|соток|\bразмер',
        'time': r'лет\b|год[ау]?\b|час|минут|часов|врем|дней|дата|числ[оа]|рабоч|этаж|месяц',
        'unit': r'за\s+(?:штук|единиц|квадрат|человека|комплект|час|слайд)|за\s+м[²2]',
        'salute': r'здрав|\bпривет|добр\w* (?:день|вечер|утро)|\bздрас',
        'loan': r'креди|ипотек|лизинг|рассроч|взнос|плат[её]ж',
        'services': r'тариф|работ|оплат|услуг|заняти|заказ|карточ|прайс|ценник',
    }.items()
}
CODE = {t: 1 << i for i, t in enumerate(PATTERNS)}


@lru_cache(maxsize=40000)
def norm(text):
    text = REDACT.sub(' ', text.lower().replace('ё', 'е'))
    return tuple('#' if t[0].isdigit() else t for t in TOKEN.findall(text) if t != '\\')


@lru_cache(maxsize=60000)
def stem(t):
    if len(t) < 5:
        return t
    s = ENDINGS.sub('', t)
    return s if len(s) > 2 else t


@lru_cache(maxsize=25000)
def mark(text):
    return sum(CODE[n] for n, rx in PATTERNS.items() if rx.search(text))


def masks(value):
    while value:
        low = value & -value
        yield low
        value -= low


def found(text, extended=False):
    candidates = {}

    def add(a, b, base, kind):
        if b > a:
            candidates.setdefault((a, b), (base, kind))

    def add_tail(a, b, base):
        tail = TAIL.match(text, b)
        if tail:
            add(a, tail.end(), base, 'tail')

    def suffixes(a, b):
        if b < len(text) and text[b] == '.':
            add(a, b + 1, b, 'dot')
        c = CUR.match(text, b)
        k = KILO.match(text, b)
        m = MEGA.match(text, b)
        for mat, typ in ((c, 'cur'), (k, 'k'), (m, 'm')):
            if not mat:
                continue
            e = mat.end()
            add(a, e, b, typ)
            if text[e - 1] == '.':
                add(a, e - 1, b, typ)
            add_tail(a, e, b)
            if e < len(text) and text[e] == '.':
                add(a, e + 1, b, typ + 'dot')
            if typ == 'cur':
                continue
            u = CUR.match(text, e)
            if u:
                add(a, u.end(), b, typ + 'cur')
                add_tail(a, u.end(), b)
                if u.end() < len(text) and text[u.end()] == '.':
                    add(a, u.end() + 1, b, typ + 'curdot')
            if typ == 'm':
                plus = COMPOUND.match(text, e)
                if plus:
                    add(a, plus.end(), b, 'mixed')
                    for tail in (KILO.match(text, plus.end()), CUR.match(text, plus.end())):
                        if tail:
                            add(a, tail.end(), b, 'mixedcur')
                            cp = CUR.match(text, tail.end())
                            if cp:
                                add(a, cp.end(), b, 'mixedcur')
        brief = TAIL.match(text, b)
        if brief and brief.end() - (b + len(brief.group().lstrip())) < 25:
            add(a, brief.end(), b, 'tail')

    for match in DIG.finditer(text):
        a, b = match.span()
        if a and text[a - 1] in '.,:' and a >= 2 and text[a - 2].isdigit():
            continue
        if a > 1 and text[a - 1] in '-#' and text[a - 2] == '#':
            continue
        add(a, b, b, 'bare')
        pre = PREFIX.search(text[max(0, a - 5) : a])
        if pre:
            add(max(0, a - 5) + pre.start(), b, b, 'curpre')
        g = NUM.match(text, a).end()
        if g > b:
            suffixes(a, g)
            add(a, g, g, 'dec' if any(ch in text[a:g] for ch in ',.:') else 'group')
            if text[b:g].strip().startswith(('.', ',', ':')):
                suffixes(a, b)
        else:
            suffixes(a, b)
        loose = re.match(rf'{SPACE}+\d{{2}}(?!\d)', text[g:])
        if loose:
            end = g + loose.end()
            if CUR.match(text, end):
                add(a, end, end, 'group')
                suffixes(a, end)
        if extended:
            summed = re.match(rf'{SPACE}*\+{SPACE}*\d{{4,}}(?!\d)', text[g:])
            if summed:
                add(a, g + summed.end(), g, 'sum')
            rng = re.match(rf'{SPACE}*[-–—]{SPACE}*\d+(?:[.,]\d+)?', text[g:])
            if rng:
                e = g + rng.end()
                add(a, e, e, 'range')
                for t in (KILO.match(text, e), MEGA.match(text, e), CUR.match(text, e)):
                    if t:
                        add(a, t.end(), e, 'rangecur')
    words = list(WORD_AMOUNT.finditer(text))
    for j, w in enumerate(words):
        a, b = w.span()
        add(a, b, b, 'word')
        suffixes(a, b)
        for other in words[j + 1 : j + 5]:
            if not text[b : other.start()].isspace() or '\n' in text[b : other.start()]:
                break
            b = other.end()
            add(a, b, b, 'words')
            suffixes(a, b)
        if WVALUES.get(w.group().lower(), 0) >= 1000:
            digits = COMPOUND.match(text, b)
            if digits:
                add(a, digits.end(), b, 'mixed')
                suffixes(a, digits.end())
    return [(a, b, base, kind) for (a, b), (base, kind) in sorted(candidates.items())]


def scalar(value, v, typ):
    nums = re.findall(r'\d+', value)
    nd = len(nums)
    if nums:
        if nd > 1 and all(len(n) == 3 for n in nums[1:]) and ',' not in value:
            n = float(''.join(nums))
        elif nd > 1 and typ == 'mixed':
            n = float(nums[0]) + float(nums[1]) / 1000
        elif nd > 1:
            n = float(nums[0] + '.' + nums[1])
        else:
            n = float(nums[0])
    else:
        vals = [WVALUES[w.group().lower()] for w in WORD_AMOUNT.finditer(value)]
        total = cur = 0
        for num in vals:
            if num in (1000, 1000000):
                total += max(cur, 1) * num
                cur = 0
            else:
                cur += num
        n = float(total + cur)
    if typ.startswith(('m', 'mixed')) and typ != 'word':
        n *= 1e6
    elif typ.startswith('k'):
        n *= 1000
    elif typ in ('cur', 'curpre', 'curdot', 'word') and n >= 500:
        pass
    elif n < 1000:
        if v == 'Transport' and n >= 0.1:
            n *= 1e6 if n < 20 else 1e3
        if v == 'Realty' and n >= 0.1:
            n *= 1e6 if n < 20 else 1e3 if n < 1000 else 1
        if v == 'Goods' and n <= 99:
            n *= 1000
    return n


seen_types = {
    'cur',
    'k',
    'm',
    'kcur',
    'mcur',
    'curpre',
    'curdot',
    'kdot',
    'mdot',
    'kcurdot',
    'mcurdot',
    'mixed',
    'mixedcur',
    'rangecur',
}


def featurize(r):
    v = r['vertical']
    messages = r['messages']
    candidates = []
    buyers = [j for j, (s, t) in enumerate(messages) if not s]
    if not buyers:
        return [], []
    first = buyers[0]
    last = buyers[-1]
    turns = []
    for j, (side, t) in enumerate(messages):
        if side:
            continue
        spans = found(t, extended=True)
        if not spans:
            continue
        turns.append((j, t, spans))
        for a, b, base, kind in spans:
            amount = t[a:b]
            candidates.append((j, a, b, base, kind, amount, scalar(amount, v, kind)))
    if not candidates:
        return [], []
    numeric_simple = [c[-1] for c in candidates if c[4] in ('bare', 'dec', 'group', 'm', 'k', 'cur')]
    maxc = max(numeric_simple, default=max(c[-1] for c in candidates))
    cand_values = {c[-1] for c in candidates if c[4] in ('bare', 'dec', 'group', 'm', 'k', 'cur')}
    seller_price = {}
    for sj, (side, sp) in enumerate(messages):
        if side and len(sp) < 850:
            sx = found(sp)
            seller_price[sj] = {
                scalar(sp[a:b], v, k)
                for a, b, _, k in sx
                if k in ('bare', 'dec', 'group', 'm', 'k', 'cur', 'word') and sp[a:b] not in ('1', '2', '3')
            }
    perturn = {}
    for c in candidates:
        perturn.setdefault(c[0], []).append(c)
    earliest = candidates[0][0]
    latest = candidates[-1][0]
    msg_texts = [t for _, t in messages]
    textmask = [mark(t) for t in msg_texts]
    sellermask = buyermask = 0
    for (s, _), msk in zip(messages, textmask):
        if s:
            sellermask |= msk
        else:
            buyermask |= msk
    final = []
    for j, t, spans in turns:
        earlier = next(
            ((s, x) for s, x in reversed(messages[max(0, j - 4) : j]) if x and x != '<IMAGE>'), (False, '')
        )
        later = next(((s, x) for s, x in messages[j + 1 : j + 5] if x and x != '<IMAGE>'), (False, ''))
        nexts = next((x for s, x in messages[j + 1 : j + 5] if s), '')
        prevs = next((x for s, x in reversed(messages[max(j - 5, 0) : j]) if s), '')
        nextb = next((x for s, x in messages[j + 1 : j + 4] if not s), '')
        prevb = next((x for s, x in reversed(messages[max(j - 3, 0) : j]) if not s), '')
        common = [
            ('vert', v),
            ('mlen', min(len(t) // 12, 10)),
            ('clen', min(len(messages) // 2, 10)),
            ('nc', min(len(candidates), 18)),
            ('tnc', min(len(spans), 10)),
            ('turnfirst', j == first),
            ('turnlast', j == last),
            ('cfirst', j == earliest),
            ('clast', j == latest),
            ('turn', min(j, 6)),
            ('nearend', min(len(messages) - j - 1, 4)),
            ('nextside', later[0]),
            ('prevside', earlier[0]),
        ]
        for name, msk in [
            ('msg', textmask[j]),
            ('nexts', mark(nexts)),
            ('prevs', mark(prevs)),
            ('nextb', mark(nextb)),
            ('prevb', mark(prevb)),
            ('sb', sellermask),
            ('bb', buyermask),
        ]:
            common.extend((name, m) for m in masks(msk))
        for n, x in [
            ('sellerprev', prevs),
            ('sellernext', nexts),
            ('before', earlier[1]),
            ('after', later[1]),
        ]:
            tok = norm(x)
            for k, token in enumerate(tok[:7]):
                common.append((n, stem(token)))
                if k < 4:
                    common.append((n + 'pos', k, stem(token)))
            if tok:
                common.append((n + 'len', min(len(tok), 10)))
        neighs = set().union(*(seller_price.get(h, set()) for h in range(j + 1, min(len(messages), j + 4))))
        pres = set().union(*(seller_price.get(h, set()) for h in range(max(j - 3, 0), j)))
        starts = sorted({a for a, _, _, _ in spans})
        maxspan = {}
        for a, b, _, _ in spans:
            maxspan[a] = max(maxspan.get(a, 0), b)
        clbreaks = [m.start() for m in CLAUSE.finditer(t)]
        span_records = perturn[j]
        for (a, b, base, kind), rec in zip(spans, span_records):
            amount, n = rec[-2:]
            p, q = t[:a], t[b:]
            left = norm(p[-100:])
            right = norm(q[:100])
            lp = p[-60:].lower().replace('ё', 'е')
            rp = q[:60].lower().replace('ё', 'е')
            prefix = p[-1:] or '^'
            suffix = q[:1] or '$'
            number = t[a:base]
            unit = t[base:b]
            form = CLEAN.sub('0', amount.lower())
            binval = min(23, int(math.log2(max(n, 1))))
            short = CLEAN.sub('0', number).lower()
            ti = bisect.bisect_left(starts, a)
            between = p[maxspan[starts[ti - 1]] :] if ti else ''
            between2 = q[: max(0, starts[ti + 1] - b)] if ti + 1 < len(starts) else ''
            isdate = bool(re.match(r'\d\d?[.:]\d\d(?!\d)', amount))
            after_num = t[base : base + 12].lower()
            fl = bisect.bisect_left(clbreaks, a)
            fr = bisect.bisect_left(clbreaks, b)
            leftcl = t[clbreaks[fl - 1] + 1 : a] if fl else p
            rightcl = t[b : clbreaks[fr]] if fr < len(clbreaks) else q
            lmark = mark(leftcl[-85:])
            rmark = mark(rightcl[:85])
            baseline = [
                ('bias',),
                ('shape', form),
                ('numshape', short),
                ('kind', kind),
                ('kindv', kind, v),
                ('kindlen', kind, len(unit.strip())),
                ('unit', unit.strip().lower()),
                ('unitstr', unit.lower()),
                ('amountlen', min(len(amount), 18)),
                ('bin', binval),
                ('binv', binval, v),
                ('digs', len(CLEAN.findall(number)), min(sum(ch.isdigit() for ch in number), 10)),
                ('firstdigit', number[:1] if number[:1].isdigit() else ''),
                ('raw', amount.lower() if len(amount) <= 12 else form),
                ('digits', re.sub(r'\D', '', number)[:10]),
                ('zeros', len(number) - len(number.rstrip('0'))),
                ('position', min(ti, 4)),
                ('revposition', min(len(starts) - ti - 1, 4)),
                ('shortmsg', len(left) + len(right) <= 2),
                ('llen', min(len(left), 8)),
                ('rlen', min(len(right), 8)),
                ('lpunc', prefix if not prefix.isalnum() else 'a'),
                ('rpunc', suffix if not suffix.isalnum() else 'a'),
                ('punct', prefix if not prefix.isalnum() else 'a', suffix if not suffix.isalnum() else 'a'),
                ('rightletter', suffix.isalpha()),
                ('leftletter', prefix.isalpha()),
                ('notlongest', maxspan[a] > b),
                ('nonend', b < len(t.rstrip(' .!?😊)'))),
                ('date', isdate),
                ('perc', q.lstrip().startswith('%')),
                ('year', number.isdigit() and len(number) == 4 and 1950 <= int(number) <= 2032),
                ('repeated', sum(amount in msg_texts[h] for h in buyers if j != h) > 0),
                ('max', n >= maxc),
                ('relmax', max(-4, min(12, int(math.log2(max(maxc, 1) / max(n, 1)))))),
                ('rank_val', min(5, sum(a > n for a in cand_values))),
                ('samevalnext', n in neighs),
                ('samevalprev', n in pres),
                ('samevalboth', n in neighs and n in pres),
                ('valsellerlower', any(0.55 < n / p < 0.99 for p in pres if p)),
                ('valsellerhigher', any(1.01 < n / p < 1.8 for p in pres if p)),
                ('flat_fraction', isdate and v not in ('Transport', 'Realty')),
                ('lowernext', bool(re.match(r'^\s*[–−~-]\s*\d', q))),
                ('upperprev', bool(re.search(r'\d\s*[–−~-]\s*$', p))),
                ('pctnext', bool(re.match(r'^\s*(?:%|проц)', q))),
                ('digitsymbol', kind, re.sub(r'\d+', '0', amount.lower())[:18]),
                ('leftlarge', len(left) > 7),
                ('rightlarge', len(right) > 7),
                ('rangehi', bool(ti and RANGE.match(between))),
                ('rangelo', bool(between2 and RANGE.match(between2))),
                ('numericleft', prefix.isdigit()),
                ('inbracket', p.rfind('<') > p.rfind('>')),
                ('numleft', bool(re.search(r'\d\s*$', p))),
                ('sameprev', bool(re.search(r'(?<!\d)' + re.escape(number) + r'(?!\d)', prevs))),
                ('samenext', bool(re.search(r'(?<!\d)' + re.escape(number) + r'(?!\d)', nexts))),
                ('nearafter', tuple(norm(after_num)[:2])),
                ('numberembedded', prefix.isalpha() and suffix.isalpha()),
                ('upper', amount != amount.lower()),
                ('untruncated', kind in seen_types),
            ]
            f = common + baseline
            affirmed = []
            for tag, (rx1, rx2) in OFFER_CUES.items():
                if rx1.search(p[-90:]):
                    affirmed.append(('first', tag))
                if rx2.search(q[:90]):
                    affirmed.append(('last', tag))
            for where, tag in affirmed:
                f.extend(
                    [
                        ('cue', where, tag),
                        ('cuev', where, tag, v),
                        ('cuekind', where, tag, kind),
                        ('cuelocal', where, tag, min(len(left), 3), min(len(right), 3)),
                        ('cuesell', where, tag, n in neighs, n in pres),
                    ]
                )
                for other in affirmed:
                    if other[0] != where:
                        f.append(('cues2', where, tag, *other))
            ls = tuple(stem(w) for w in left[-3:])
            rs = tuple(stem(w) for w in right[:3])
            for ix in range(1, len(ls) + 1):
                for iy in range(1, len(rs) + 1):
                    f.append(('middle', *ls[-ix:], '@', *rs[:iy]))
            tailnum = len(re.findall(r'\d+', rightcl))
            f.extend(
                [
                    ('num_in_clause', min(tailnum, 5), min(len(re.findall(r'\d+', leftcl)), 5)),
                    ('typedshort', v, kind, len(left) <= 4, len(right) <= 4),
                    ('maskboth', any(t == 'buyer_limit' or t == 'purchase' for _, t in affirmed), v, kind),
                ]
            )

            for fi in baseline:
                if fi[0] in (
                    'kind',
                    'rangehi',
                    'rangelo',
                    'll',
                    'llen',
                    'rlen',
                    'position',
                    'revposition',
                    'sameprev',
                    'samenext',
                    'nearafter',
                    'date',
                    'year',
                    'numberembedded',
                    'shortmsg',
                    'notlongest',
                    'max',
                ):
                    f.append(('typed', v, *fi))
            for lab, seq in [('l', left[-9:][::-1]), ('r', right[:9])]:
                st = tuple(stem(w) for w in seq)
                for ix, w in enumerate(seq):
                    f.append((lab + 'bag', w))
                    f.append((lab + 'bagst', st[ix]))
                    if ix < 6:
                        f.extend([(lab, ix, w), (lab + 'st', ix, st[ix])])
                    if ix == 0:
                        f.extend(
                            [(lab + '0v', v, w), (lab + '0kind', kind, w), (lab + '0skind', kind, st[ix])]
                        )
                    if ix < len(seq) - 1:
                        f.append((lab + 'bi', min(3, ix), *st[ix : ix + 2]))
                for l in range(2, min(len(st), 5) + 1):
                    f.append((lab + 'stprefix', *st[:l]))
                    f.append((lab + 'prefix', *seq[:l]))
            for k in range(1, 13):
                if len(lp) >= k:
                    f.append(('cl', CLEAN.sub('0', lp[-k:])))
                    if k <= 6:
                        f.append(('clk', kind, CLEAN.sub('0', lp[-k:])))
                if len(rp) >= k:
                    f.append(('cr', CLEAN.sub('0', rp[:k])))
                    if k <= 6:
                        f.append(('crk', kind, CLEAN.sub('0', rp[:k])))
            for nm, mask in [('lm', lmark), ('rm', rmark), ('both', lmark & rmark)]:
                for m in masks(mask):
                    f.extend([(nm, m), (nm + 'v', v, m), (nm + 'kind', kind, m)])
            leftone = stem(left[-1]) if left else '^'
            rightone = stem(right[0]) if right else '$'
            f.extend(
                [
                    ('across', leftone, rightone),
                    ('acrosskind', kind, leftone, rightone),
                    ('comp', kind, prefix, suffix),
                ]
            )
            encoded = sorted({hash(x) & (SIZE - 1) for x in f})
            final.append(encoded)
    return candidates, final
