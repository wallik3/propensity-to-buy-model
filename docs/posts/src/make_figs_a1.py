# Figures for the LinkedIn article: flow (KPI labels), temperature scorecard, bandit loop.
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

data = [("Hospital bill", [6.51, 3.63, 3.31, 1.94], ["hot", "hot", "warm", "cold"], "hot 2 months, then warm 1"),
        ("Job change", [4.459, 2.746, 2.307, 1.754], ["hot", "warm", "warm", "cold"], "hot 1 month, then warm 2"),
        ("Salary raise", [2.21, 1.70, 1.24, 1.23], ["warm", "cold", "cold", "cold"], "warm 1 month"),
        ("Bonus", [2.42, 1.61, 1.72, 1.38], ["warm", "cold", "cold", "cold"], "warm 1 month")]
fill = {"hot": "#e8743b", "warm": "#f2c14e", "cold": "#c3cad2"}
avg, ymax = 1.41, 7.0
W, H, x0, y0, ph = 244, 250, 34, 30, 170
bw, gap = 30, 12
def Y(v): return y0 + ph * (1 - v / ymax)
panels = []
for name, vals, temps, rule in data:
    g = [f'<text x="{x0}" y="16" class="big">{name}</text>']
    for t in (0, 2, 4, 6):
        g.append(f'<line x1="{x0}" x2="{W-6}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#e1e6eb"/>')
        g.append(f'<text x="{x0-6}" y="{Y(t)+4:.1f}" class="ax" text-anchor="end">{t}%</text>')
    for i, (v, tp) in enumerate(zip(vals, temps)):
        x = x0 + 12 + i * (bw + gap)
        g.append(f'<rect x="{x}" y="{Y(v):.1f}" width="{bw}" height="{Y(0)-Y(v):.1f}" rx="4" fill="{fill[tp]}"/>')
        g.append(f'<text x="{x+bw/2}" y="{Y(v)-6:.1f}" class="lab" text-anchor="middle">{v:.1f}</text>')
        g.append(f'<text x="{x+bw/2}" y="{Y(0)+16:.1f}" class="ax" text-anchor="middle">{i}</text>')
    g.append(f'<line x1="{x0}" x2="{W-6}" y1="{Y(avg):.1f}" y2="{Y(avg):.1f}" stroke="#17202b" stroke-dasharray="4 4"/>')
    g.append(f'<text x="{x0+(W-6-x0)/2}" y="{Y(0)+34:.1f}" class="ax" text-anchor="middle">months since the event</text>')
    g.append(f'<text x="{x0}" y="{H-2}" class="lab">rule: {rule}</text>')
    panels.append(f'<svg width="{W}" height="{H}">' + ''.join(g) + '</svg>')
key = ''.join(f'<span class="k"><i style="background:{fill[t]}"></i>{t}</span>' for t in ("hot", "warm", "cold"))
key += '<span class="k"><svg width="22" height="10"><line x1="0" x2="22" y1="5" y2="5" stroke="#17202b" stroke-dasharray="4 4"/></svg>average, 1.4%</span>'
body = ('<body><div class="card" id="fig"><h1>A life event lifts buying most in the month it shows up, then fades</h1>'
        '<p class="lede">Bought within 3 months (%), by months since the event shows up in transactions. The bar colour is the temperature our rules give. Customers without a policy, June 2024 to September 2025.</p>'
        f'<div class="legend">{key}</div><div class="row" style="gap:28px">' + ''.join(panels) + '</div>'
        '<p class="foot">Simulated data. 850 to 4,500 customer-months per bar.</p></div></body></html>')
open(f'{D}/fig-a1-temperature.html', 'w', encoding='utf-8').write(head.replace('{T}', 'Temperature scorecard') + body)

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
