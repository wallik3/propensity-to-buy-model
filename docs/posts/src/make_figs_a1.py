# Figures for the LinkedIn article: flow (KPI labels), grid, temperature, scorecard and channels on the
# called leads of July to September 2025, and the bandit loop. Values come from a run of the pipeline (simulated data).
import sys
D = sys.argv[1]   # docs/posts/src
s = open(f'{D}/fig-p1-flow.html', encoding='utf-8').read()
reps = [('<title>Two Topics</title>', '<title>One solution per KPI</title>'),
        ('<h1>Two topics, each with a solution on top, and the result</h1>', '<h1>One solution for each KPI, and the result</h1>'),
        ('The pipeline scores every customer each month, and a lead stays open for 3 months. Simulated bank: 20,000 customers over 24 months.',
         'Each month we pick 1,500 offers, and a lead counts as bought within 3 months. Simulated bank: 20,000 customers over 24 months.'),
        ('<div class="n">Topic 1</div>', '<div class="n">KPI 1: bought rate</div>'),
        ('<div class="n">Topic 2</div>', '<div class="n">KPI 2: margin per offer</div>'),
        ('1.8% → 4.3%', '1.82% → 4.35%')]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(f'{D}/fig-a1-flow.html', 'w', encoding='utf-8').write(s)
head = s.split('<body>')[0].replace('<title>One solution per KPI</title>', '<title>{T}</title>')

# Called leads: the "before" list (temperature rules, agent call, standard plan at list price),
# July to September 2025, 4,500 offers. Expected bought rate (%) from the simulation's answer key.
BLUES = ['#e3eefb', '#c2dbf6', '#94bff0', '#5f9fe8', '#257de0', '#1b64be', '#134a8f']
INK, AXIS = '#17202b', '#c3cad2'
def blue(v, lo, hi):
    i = int(round((len(BLUES) - 1) * min(max((v - lo) / (hi - lo), 0), 1)))
    return BLUES[i], ('#fff' if i >= 4 else INK)
def esc(x): return str(x).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
def tx(x, y, s, cls='ax', anchor='start', extra=''):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'

LEAD_NOTE = 'Leads the temperature rules picked and an agent called, offered the standard plan at list price, July to September 2025: 4,500 offers.'
fill = {"hot": "#e8743b", "warm": "#f2c14e", "cold": "#c3cad2"}

# ---- grid: ML tier x temperature
rate = {'high': {'hot': 10.356, 'warm': 5.330, 'cold': 3.384, 'All': 6.361},
        'medium': {'hot': 2.417, 'warm': 2.044, 'cold': 1.981, 'All': 2.062},
        'low': {'hot': 0.553, 'warm': 0.535, 'cold': 0.312, 'All': 0.376},
        'All': {'hot': 5.214, 'warm': 2.150, 'cold': 0.932, 'All': 1.817}}
n = {'high': {'hot': 260, 'warm': 294, 'cold': 247, 'All': 801},
     'medium': {'hot': 143, 'warm': 295, 'cold': 565, 'All': 1003},
     'low': {'hot': 201, 'warm': 560, 'cold': 1935, 'All': 2696},
     'All': {'hot': 604, 'warm': 1149, 'cold': 2747, 'All': 4500}}
R, C = ['high', 'medium', 'low'], ['hot', 'warm', 'cold']
cw, rh, L0, top, gap = 128, 76, 150, 44, 14
W = L0 + 4 * cw + gap + 10; H = top + 4 * rh + gap + 10
sv = [f'<svg width="{W}" height="{H}">']
for k, tp in enumerate(C + ['All']):
    x = L0 + k * cw + (gap if k == 3 else 0)
    sv.append(tx(x + cw / 2, top - 14, 'all temperatures' if tp == 'All' else tp, 'labb', 'middle'))
sub = {'high': 'top 10% of scores', 'medium': 'next 20%', 'low': 'other 70%', 'All': ''}
order = 1
for r, tier in enumerate(R + ['All']):
    y = top + r * rh + (gap if r == 3 else 0)
    sv.append(tx(L0 - 14, y + rh / 2 + (0 if tier == 'All' else -2), 'all tiers' if tier == 'All' else tier, 'big', 'end'))
    if sub[tier]:
        sv.append(tx(L0 - 14, y + rh / 2 + 16, sub[tier], 'ax', 'end'))
    for k, tp in enumerate(C + ['All']):
        x = L0 + k * cw + (gap if k == 3 else 0)
        v, cnt = rate[tier][tp], n[tier][tp]
        if tier == 'All' or tp == 'All':
            sv.append(f'<rect x="{x+3}" y="{y+3}" width="{cw-6}" height="{rh-6}" rx="6" fill="#fff" stroke="{AXIS}" stroke-width="1.5"/>')
            tc = INK
        else:
            f, tc = blue(v, 0.0, 10.5)
            sv.append(f'<rect x="{x+3}" y="{y+3}" width="{cw-6}" height="{rh-6}" rx="6" fill="{f}"/>')
            sv.append(f'<text x="{x+12}" y="{y+20}" style="font-size:11px;fill:{tc};opacity:.8">#{order}</text>'); order += 1
        sv.append(f'<text x="{x+cw/2}" y="{y+rh/2+5}" text-anchor="middle" style="font-size:20px;font-weight:600;fill:{tc}">{v:.1f}%</text>')
        sv.append(f'<text x="{x+cw/2}" y="{y+rh/2+23}" text-anchor="middle" style="font-size:11.5px;fill:{tc};opacity:.85">n = {cnt:,}</text>')
sv.append('</svg>')
P = 'class="sub" style="font-size:14px;color:#3b4652"'
hh, avg = rate['high']['hot'], rate['All']['All']
side = (f'<div style="width:280px;margin-top:40px"><h3>Reading it</h3>'
        f'<p {P}>Average: <b>{avg:.2f}%</b> bought within 3 months.</p>'
        f'<p {P}>The ML tier separates most: high {rate["high"]["All"]:.1f}% against low {rate["low"]["All"]:.1f}%, '
        f'{rate["high"]["All"]/rate["low"]["All"]:.0f} times as much.</p>'
        f'<p {P}>Temperature adds on top: in the high tier, hot leads bought {hh/rate["high"]["cold"]:.1f} times as often as cold ones. '
        'Part of that is the call itself, which this simulation makes stronger for hot leads.</p>'
        f'<p {P}>The rules put {n["low"]["All"]/n["All"]["All"]:.0%} of the calls on the low tier.</p>'
        f'<p {P}>#1 to #9 is the contact order of the new list: tier first, then temperature.</p></div>')
body = ('<body><div class="card" id="fig"><h1>Rule-based temperature × ML tier: who bought</h1>'
        f'<p class="lede">Expected share who bought within 3 months (simulation answer key). {LEAD_NOTE}</p>'
        f'<div class="row"><div>{"".join(sv)}</div>{side}</div>'
        '<p class="foot">Simulated data. The ML tier comes from a model trained only on earlier months.</p></div></body></html>')
open(f'{D}/fig-a1-grid.html', 'w', encoding='utf-8').write(head.replace('{T}', 'Buy grid') + body)

# ---- temperature: by the event behind it
rows = [("Hospital bill", "hot 2 months, then warm 1", [("hot", 5.121, 460), ("warm", 1.948, 210)]),
        ("Job change", "hot 1 month, then warm 2", [("hot", 5.512, 144), ("warm", 2.876, 285)]),
        ("Salary raise", "warm 1 month", [("warm", 1.724, 150)]),
        ("Bonus", "warm 1 month", [("warm", 1.95001, 504)]),
        ("No recent event", "cold", [("cold", 0.932, 2747)])]
avg, xmax = 1.817, 6.0
L, BW, bh, W = 330, 330, 22, 760
X = lambda v: L + v / xmax * BW
y, g = 30, []
for v in (0, 2, 4, 6):
    g.append(tx(X(v), 16, f'{v}%', 'ax', 'middle'))
for name, rule, bars in rows:
    y0r = y
    for tp, v, cnt in bars:
        g.append(f'<rect x="{L}" y="{y}" width="{X(v)-L:.1f}" height="{bh}" rx="4" fill="{fill[tp]}"/>')
        g.append(tx(X(v) + 8, y + 16, f'{v:.1f}%', 'labb'))
        g.append(tx(X(v) + 56, y + 16, f'{tp}, n = {cnt:,}', 'ax'))
        y += bh + 6
    mid = (y0r + y - 6) / 2
    g.append(tx(0, mid - 2, name, 'big'))
    g.append(tx(0, mid + 16, f'rule: {rule}', 'ax'))
    y += 16
    g.append(f'<line x1="0" x2="{W}" y1="{y-9}" y2="{y-9}" stroke="#e1e6eb"/>')
grid = ''.join(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="24" y2="{y-9}" stroke="#e1e6eb"/>' for v in (2, 4, 6))
g.insert(0, grid)
g.append(f'<line x1="{X(avg):.1f}" x2="{X(avg):.1f}" y1="24" y2="{y-9}" stroke="{INK}" stroke-dasharray="4 4"/>')
svg = f'<svg width="{W}" height="{y}">' + ''.join(g) + '</svg>'
key = ''.join(f'<span class="k"><i style="background:{fill[t]}"></i>{t}</span>' for t in ("hot", "warm", "cold"))
key += f'<span class="k"><svg width="22" height="10"><line x1="11" x2="11" y1="0" y2="10" stroke="{INK}" stroke-dasharray="3 2"/></svg>average, {avg:.2f}%</span>'
body = ('<body><div class="card" id="fig"><h1>Bought rate of called leads, by temperature and the event behind it</h1>'
        f'<p class="lede">Expected share who bought within 3 months (simulation answer key). {LEAD_NOTE} The bar colour is the temperature our rules gave.</p>'
        f'<div class="legend">{key}</div>{svg}'
        '<p class="foot">Simulated data. Part of the gap between hot and cold is the call itself: in this simulation a call lifts hot leads more, set by hand.</p></div></body></html>')
open(f'{D}/fig-a1-temperature.html', 'w', encoding='utf-8').write(head.replace('{T}', 'Temperature scorecard') + body)

# ---- ML scorecard: drivers (AUC lost, 10 out-of-time months) and the called leads' bought rates
drivers = [("Affordability", 0.0504, "Premium under 3% of income: 4.6% bought. Over 9%: 0.1%."),
           ("Cover held elsewhere", 0.0116, "Already insured elsewhere: 0.6% against 2.0%."),
           ("Family", 0.0085, "With dependents: 2.2% against 1.5% without."),
           ("Life-event triggers", 0.0038, "Hospital bill in the last 3 months: 4.1% against 1.4%."),
           ("Medical spending", 0.0010, "Any clinic visit in the last year: 1.8% against 2.0% without."),
           ("Age", 0.0004, "Peaks at 35 to 45 (3.0%), but the tariff already prices by age.")]
rowsH, W1, BX = 52, 640, 450
mx = max(v for _, v, _ in drivers)
g = [tx(0, 12, 'driver, and the bought rate of called leads', 'ax'), tx(BX, 12, 'AUC lost if removed', 'ax')]
for i, (name, v, fact) in enumerate(drivers):
    yy = 24 + i * rowsH
    g.append(tx(0, yy + 15, name, 'labb'))
    g.append(tx(0, yy + 34, fact, 'ax', 'start', 'style="font-size:12.5px"'))
    w = max(v / mx * 120, 2)
    g.append(f'<rect x="{BX}" y="{yy+4}" width="{w:.1f}" height="13" rx="3" fill="#257de0"/>')
    g.append(tx(BX + w + 8, yy + 15, f'{v:.3f}' if v >= 0.001 else '<0.001', 'labb'))
    g.append(f'<line x1="0" x2="{W1}" y1="{yy+rowsH-6}" y2="{yy+rowsH-6}" stroke="#e1e6eb"/>')
svg = f'<svg width="{W1}" height="{24 + rowsH * len(drivers)}">' + ''.join(g) + '</svg>'
body = ('<body><div class="card" id="fig"><h1>What drives the ML score</h1>'
        '<p class="lede">Logistic regression on 44 features from the bank\'s own tables, refitted each month on earlier months only. '
        'Out-of-time AUC 0.76 on everyone without a policy, December 2024 to September 2025. '
        'Bars: AUC lost when a group of features is removed and the model refitted, average of 10 months.</p>'
        f'{svg}'
        f'<p class="foot">Simulated data. Bought rates: expected, from the answer key. {LEAD_NOTE} Average 1.82%.</p></div></body></html>')
open(f'{D}/fig-a1-scorecard.html', 'w', encoding='utf-8').write(head.replace('{T}', 'Buy scorecard') + body)

# ---- channels: the cell table on the 3 test months, spliced into the Post 1 channel figure
cells = [("high-hot", 260, {"agent call": 10.356, "SMS": 7.116, "app push": 7.144}),
         ("high-warm", 294, {"agent call": 5.330, "SMS": 5.807, "app push": 5.523}),
         ("high-cold", 3627, {"agent call": 3.371, "SMS": 4.037, "app push": 5.134}),
         ("medium-hot", 143, {"agent call": 2.417, "SMS": 1.558, "app push": 1.002}),
         ("medium-warm", 176, {"agent call": 2.539, "SMS": 2.778, "app push": 1.960})]
chans = ['agent call', 'SMS', 'app push']
cw, rh, L0 = 104, 40, 168
W = L0 + 3 * cw + 70
sv = [f'<svg width="{W}" height="{40 + rh * len(cells)}">']
for k, c in enumerate(chans):
    sv.append(tx(L0 + k * cw + cw / 2, 22, c, 'labb', 'middle'))
sv.append(tx(L0 + 3 * cw + 12, 22, 'leads', 'ax'))
for r, (cell, leads, br) in enumerate(cells):
    yy = 34 + r * rh
    best = max(br, key=br.get)
    sv.append(tx(L0 - 12, yy + rh / 2 + 4, cell.replace('-', ' · '), 'lab', 'end'))
    for k, c in enumerate(chans):
        x = L0 + k * cw
        f, tc = blue(br[c], 0, 8)
        sv.append(f'<rect x="{x+3}" y="{yy+3}" width="{cw-6}" height="{rh-6}" rx="5" fill="{f}" '
                  + ('stroke="#f47230" stroke-width="3"' if c == best else '') + '/>')
        sv.append(f'<text x="{x+cw/2}" y="{yy+rh/2+5}" text-anchor="middle" style="font-size:14px;font-weight:{600 if c == best else 400};fill:{tc}">{br[c]/100:.1%}</text>')
    sv.append(tx(L0 + 3 * cw + 12, yy + rh / 2 + 4, f'{leads:,}', 'ax'))
sv.append('</svg>')
s = open(f'{D}/fig-p1-channels.html', encoding='utf-8').read()
a = s.index('<h3>Bought rate by cell and channel</h3>')
b0 = s.index('<svg', a); b1 = s.index('</svg>', b0) + len('</svg>')
old_sub = '<p class="sub">expected, answer key, all contact lists; outlined: best channel in the cell</p>'
assert s.count(old_sub) == 1
s = s[:b0] + ''.join(sv) + s[b1:]
s = s.replace(old_sub, '<p class="sub">expected, answer key, the 3 test months (July to September 2025); outlined: best channel in the cell</p>')
# policy bars in reading order: the bandit right below always app push, the oracle last
pol = [('always agent call (before)', 0.038396, 238.44, 'base'), ('always SMS', 0.042023, 381.80, 'base'),
       ('A/B test, equal split', 0.043564, 361.44, 'base'), ('always app push', 0.050200, 462.01, 'base'),
       ('bandit (Thompson sampling)', 0.052396, 460.40, 'bandit'), ('oracle: knows the best channel', 0.053011, 466.86, 'oracle')]
W2, rh2, L2 = 520, 34, 210
bv = [f'<svg width="{W2}" height="{24 + rh2 * len(pol)}">', tx(L2, 12, 'bought rate', 'ax'), tx(W2 - 4, 12, 'margin per offer', 'ax', 'end')]
for i, (name, v, mg, kind) in enumerate(pol):
    yy = 22 + i * rh2
    w = v / 0.055 * (W2 - L2 - 150)
    col = {'bandit': '#f47230', 'oracle': '#134a8f', 'base': BLUES[3]}[kind]
    bv.append(tx(L2 - 10, yy + 16, name, 'labb' if kind == 'bandit' else 'lab', 'end'))
    bv.append(f'<rect x="{L2}" y="{yy+5}" width="{w:.1f}" height="16" rx="3" fill="{col}"/>')
    bv.append(tx(L2 + w + 8, yy + 18, f'{v:.2%}', 'labb'))
    bv.append(tx(W2 - 4, yy + 18, f'{mg:,.0f} THB', 'ax', 'end'))
bv.append('</svg>')
a = s.index('<h3>Bought rate and margin per offer, by policy</h3>')
b0 = s.index('<svg', a); b1 = s.index('</svg>', b0) + len('</svg>')
s = s[:b0] + ''.join(bv) + s[b1:]
s = s.replace('<title>Channel Bandit</title>', '<title>Channel bandit</title>')
old_foot = 'where a call sells 9.7% against 6.4% for an app push'
assert s.count(old_foot) == 1
s = s.replace(old_foot, 'where a call sells 10.4% against 7.1% for an app push in the test months')
open(f'{D}/fig-a1-channels.html', 'w', encoding='utf-8').write(s)

step = lambda n, h, t: f'<div class="topic" style="width:190px"><div class="n">{n}</div><h2 style="font-size:16.5px">{h}</h2><p class="m" style="margin:0">{t}</p></div>'
arrow = '<div class="arrow"><svg width="34" height="24"><line x1="2" y1="12" x2="26" y2="12" stroke="#c3cad2" stroke-width="2"/><path d="M24 6 L32 12 L24 18" fill="none" stroke="#c3cad2" stroke-width="2"/></svg></div>'
steps = [step("Each month", "1,500 leads", "drawn from the grid, each in one of 9 cells (ML tier × temperature)"),
         step("For each lead", "Draw a bought rate per channel", "from that cell's guess for agent call, SMS and app push"),
         step("Send", "Offer by the channel with the highest draw", "call 100 THB, SMS 5 THB, app push 1 THB"),
         step("3 months later", "Bought or not", "the result updates that cell's guess for that channel")]
flow = '<div class="flow">' + arrow.join(steps) + '</div>'
back = ('<svg width="940" height="46"><path d="M840 4 V30 H110 V10" fill="none" stroke="#257de0" stroke-width="2"/>'
        '<path d="M104 14 L110 4 L116 14" fill="none" stroke="#257de0" stroke-width="2"/>'
        '<text x="475" y="44" class="lab" text-anchor="middle" style="fill:#1b64be">sharper guesses steer the offers made from then on</text></svg>')
cells = []
for m in range(1, 37):
    test = m > 33
    cells.append(f'<rect x="{(m-1)*25}" y="0" width="22" height="22" rx="4" fill="{"#257de0" if test else "#e3eefb"}"/>'
                 + (f'<text x="{(m-1)*25+11}" y="38" class="ax" text-anchor="middle">{m}</text>' if m in (1, 9, 33, 36) else ''))
tl = (f'<svg width="900" height="44">{"".join(cells)}</svg>'
      '<div class="legend" style="margin-top:6px"><span class="k"><i style="background:#e3eefb"></i>months 1 to 33: learn on earlier contact lists</span>'
      '<span class="k"><i style="background:#257de0"></i>months 34 to 36: graded on lists it never saw</span></div>')
body = ('<body><div class="card" id="fig"><h1>The bandit learns each channel\'s bought rate, cell by cell</h1>'
        '<p class="lede">Thompson sampling keeps one guess per cell and channel. It starts with no results, so early offers are spread across channels, and it improves as sales come back.</p>'
        + flow + back + '<h3 style="margin-top:18px">36 simulated months, run 20 times</h3>' + tl +
        '<p class="foot">Simulated data. The channel effects are a mock-up set by hand; the bandit is not told them.</p></div></body></html>')
open(f'{D}/fig-a1-bandit-loop.html', 'w', encoding='utf-8').write(head.replace('{T}', 'Bandit loop') + body)

# ---- what the bandit learns per cell: channel share by month (20 runs), and its beliefs (one run)
import csv, math
from scipy.stats import beta as beta_dist
# from python -m ptb.pipeline (channel_allocation.csv, channel_beliefs.csv); the bandit step runs on the ML grid list
rows_a = [r for r in csv.DictReader(open(f'{D}/data/channel_allocation.csv')) if r['strategy'] == 'ML grid']
rows_b = [r for r in csv.DictReader(open(f'{D}/data/channel_beliefs.csv')) if r['strategy'] == 'ML grid' and r['seed'] == '0']
CELLS5 = ['high-hot', 'high-warm', 'high-cold', 'medium-hot', 'medium-warm']
CH = ['agent call', 'SMS', 'app push']
share = {(r['cell'], r['channel'], int(r['batch'])): float(r['share']) for r in rows_a}
belief = {(r['cell'], r['channel']): (float(r['a']), float(r['b']), float(r['offers'])) for r in rows_b}
# true bought rate (%) on the contact lists it learned from, Dec 2024 to Jun 2025 (answer key)
truth = {('high-hot', 'agent call'): 9.450, ('high-hot', 'SMS'): 6.501, ('high-hot', 'app push'): 6.093,
         ('high-warm', 'agent call'): 4.265, ('high-warm', 'SMS'): 4.653, ('high-warm', 'app push'): 4.528,
         ('high-cold', 'agent call'): 2.573, ('high-cold', 'SMS'): 3.091, ('high-cold', 'app push'): 3.919,
         ('medium-hot', 'agent call'): 2.424, ('medium-hot', 'SMS'): 1.538, ('medium-hot', 'app push'): 0.974,
         ('medium-warm', 'agent call'): 2.530, ('medium-warm', 'SMS'): 2.770, ('medium-warm', 'app push'): 1.993}
NB, NT = 36, 3
def ramp(f):
    """0..1 on the blue ramp, interpolated."""
    f = min(max(f, 0), 1) * (len(BLUES) - 1); i = min(int(f), len(BLUES) - 2); t = f - i
    c0, c1 = BLUES[i], BLUES[i + 1]
    rgb = [round(int(c0[k:k+2], 16) * (1 - t) + int(c1[k:k+2], 16) * t) for k in (1, 3, 5)]
    return '#%02x%02x%02x' % tuple(rgb)
cw, rh, gapc, gapg = 14, 20, 8, 12
LX, HX = 190, 0
HX = LX
def colx(b): return HX + b * cw + (gapc if b >= NB - NT else 0)
heat_w = colx(NB - 1) + cw
PX = heat_w + 70; PW = 300; XMAX = 12.0
W = PX + PW + 70
def rowy(g, k): return 46 + g * (3 * rh + gapg) + k * rh
H = rowy(len(CELLS5) - 1, 2) + rh + 40
sv = [f'<svg width="{W}" height="{H}">']
sv.append(tx(HX, 14, 'share of the cell\'s offers by channel, each month (average of 20 runs)', 'labb'))
sv.append(tx(PX, 14, 'its estimate of each channel\'s bought rate (one run)', 'labb'))
sv.append(tx((colx(NB - NT) + heat_w) / 2, 36, 'test', 'ax', 'middle'))
for g, cell in enumerate(CELLS5):
    best = max(CH, key=lambda c: truth[(cell, c)])
    y0 = rowy(g, 0)
    sv.append(tx(0, y0 + 1.5 * rh + 5, cell.replace('-', ' · '), 'big'))
    for k, ch in enumerate(CH):
        y = rowy(g, k)
        sv.append(tx(LX - 16, y + rh / 2 + 4, ch, 'labb' if ch == best else 'lab', 'end'))
        if ch == best:
            sv.append(f'<circle cx="{LX - 7}" cy="{y + rh / 2:.1f}" r="3.5" fill="#f47230"/>')
        for b in range(NB):
            v = share.get((cell, ch, b), 0.0)
            sv.append(f'<rect x="{colx(b)}" y="{y + 1}" width="{cw - 1}" height="{rh - 2}" fill="{ramp(v)}"/>')
        test = sum(share.get((cell, ch, b), 0.0) for b in range(NB - NT, NB)) / NT
        sv.append(tx(heat_w + 8, y + rh / 2 + 4, f'{test:.0%}', 'labb' if ch == best else 'ax'))
        # belief strip: beta density, scaled to its own peak
        a, bb, n = belief[(cell, ch)]
        xs = [XMAX * (i + 0.5) / 150 / 100 for i in range(150)]
        d = [beta_dist.pdf(x, a, bb) for x in xs]
        mx = max(d) or 1
        for i, dv in enumerate(d):
            if dv / mx > 0.02:
                sv.append(f'<rect x="{PX + i * PW / 150:.1f}" y="{y + 1}" width="{PW / 150 + 0.3:.2f}" height="{rh - 2}" fill="{ramp(dv / mx)}"/>')
        sv.append(f'<rect x="{PX}" y="{y + 1}" width="{PW}" height="{rh - 2}" fill="none" stroke="#e1e6eb"/>')
        tvx = PX + truth[(cell, ch)] / XMAX * PW
        sv.append(f'<line x1="{tvx:.1f}" x2="{tvx:.1f}" y1="{y}" y2="{y + rh}" stroke="#17202b" stroke-width="2"/>')
        sv.append(tx(PX + PW + 8, y + rh / 2 + 4, f'{a / (a + bb):.1%}', 'labb' if ch == best else 'ax'))
yb = H - 14
for b in (0, 8, 17, 26, 32, 35):
    sv.append(tx(colx(b) + cw / 2, yb, str(b + 1), 'ax', 'middle'))
for v in (0, 4, 8, 12):
    sv.append(tx(PX + v / XMAX * PW, yb, f'{v}%', 'ax', 'middle'))
sv.append(tx(heat_w + 8, 36, 'avg', 'ax'))
sv.append(tx(PX + PW + 8, 36, 'mean', 'ax'))
sv.append('</svg>')
grad = ''.join(f'<i style="background:{ramp(f / 10)};width:9px;height:12px;display:inline-block"></i>' for f in range(11))
key = (f'<div class="legend"><span class="k">share of offers, or likelihood: 0 {grad} high</span>'
       '<span class="k"><svg width="10" height="14"><line x1="5" x2="5" y1="0" y2="14" stroke="#17202b" stroke-width="2"/></svg>true bought rate on the lists it learned from</span>'
       '<span class="k"><svg width="10" height="10"><circle cx="5" cy="5" r="4" fill="#f47230"/></svg>best channel in the cell</span></div>')
body = ('<body><div class="card" id="fig"><h1>What the bandit learns in each cell</h1>'
        '<p class="lede">Thompson sampling on leads from the ML grid, 1,500 offers a month. Left: how each cell\'s offers split across channels, month by month; '
        'the first months are split evenly because no results have come back yet. Right: the beta distribution it holds for each channel\'s bought rate '
        'going into the test months (month 34, results up to month 31), in one run. A narrow dark band means it is sure; a wide pale one means it has seen few offers.</p>'
        f'{key}{"".join(sv)}'
        '<p class="foot">Simulated data. Columns are campaign months 1 to 36. "avg": share in the test months, 34 to 36. "mean": the mean of its beta distribution.</p></div></body></html>')
open(f'{D}/fig-a1-bandit-learn.html', 'w', encoding='utf-8').write(head.replace('{T}', 'Bandit learning') + body)
