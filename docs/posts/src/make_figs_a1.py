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
