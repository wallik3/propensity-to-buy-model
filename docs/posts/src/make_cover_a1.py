# Cover image for the LinkedIn article: 1,500 offers as dots, buyers lit, before vs after.
# Buyers = bought rate x 1,500 offers (before 1.82%, after 4.35%, from the pipeline run; simulated data).
# Dot positions are random (seeded) and only show how many buy, not who.
import sys
import numpy as np

D = sys.argv[1]   # docs/posts/src
N, COLS, ROWS, PITCH, R, RL = 1500, 60, 25, 11.6, 3.3, 5.4
BG, IDLE, LIT = '#0f1720', '#2b3848', '#ff8a4c'


def dots(rate, seed):
    k = round(N * rate / 100)
    lit = set(np.random.default_rng(seed).choice(N, size=k, replace=False).tolist())
    w, h = COLS * PITCH, ROWS * PITCH
    out = [f'<svg width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.1f} {h:.1f}">',
           '<defs><filter id="glow" x="-200%" y="-200%" width="500%" height="500%">'
           '<feGaussianBlur stdDeviation="5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>']
    idle, hot = [], []
    for i in range(N):
        x, y = (i % COLS + .5) * PITCH, (i // COLS + .5) * PITCH
        (hot if i in lit else idle).append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{RL if i in lit else R}"/>')
    out.append(f'<g fill="{IDLE}">{"".join(idle)}</g>')
    out.append(f'<g fill="{LIT}" filter="url(#glow)">{"".join(hot)}</g></svg>')
    return k, ''.join(out)


def panel(tag, how, rate, margin, seed, after):
    k, svg = dots(rate, seed)
    cls = 'after' if after else 'before'
    return (f'<div class="panel {cls}"><p class="tag">{tag}</p><p class="how">{how}</p>'
            f'<div class="stats"><div><p class="sl">bought rate</p><p class="sv">{rate:.2f}%</p></div>'
            f'<div><p class="sl">margin per offer</p><p class="sv">{margin:,} <span class="u">THB</span></p></div></div>'
            f'{svg}<p class="cap"><b>{k}</b> buyers in 1,500 offers</p></div>')


html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Article cover</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap">
<style>
html,body{{margin:0;background:{BG}}}
#fig{{width:1920px;height:1080px;box-sizing:border-box;padding:92px 150px 0;background:{BG};color:#fff;
  font-family:"IBM Plex Sans",sans-serif;position:relative;overflow:hidden}}
.eyebrow{{font-size:26px;font-weight:600;letter-spacing:.14em;text-transform:uppercase;color:{LIT};margin:0 0 20px}}
h1{{font-size:80px;line-height:1.05;font-weight:600;letter-spacing:-.02em;margin:0}}
.row{{display:flex;justify-content:space-between;margin-top:62px}}
.panel p{{margin:0}}
.tag{{font-size:24px;font-weight:600;letter-spacing:.14em;text-transform:uppercase}}
.before .tag{{color:#8d99a6}} .after .tag{{color:{LIT}}}
.how{{font-size:25px;color:#8d99a6;margin-top:4px!important}}
.stats{{display:flex;gap:56px;margin:18px 0 22px}}
.sl{{font-size:22px;color:#8d99a6}}
.sv{{font-size:62px;font-weight:600;letter-spacing:-.02em;line-height:1.05}}
.before .sv{{color:#c9d1d9}}
.u{{font-size:30px;font-weight:500;color:#8d99a6}}
.cap{{font-size:24px;color:#8d99a6;margin-top:14px!important}} .cap b{{color:#fff;font-weight:600}}
.after .cap b{{color:{LIT}}}
.foot{{position:absolute;left:150px;right:150px;bottom:74px;display:flex;justify-content:space-between;font-size:23px;color:#6f7c8a}}
</style></head><body><div id="fig">
<p class="eyebrow">Health insurance · Bancassurance</p>
<h1>Who gets a health insurance offer,<br>and at what price?</h1>
<div class="row">
{panel('Before', 'Rules, agent call, list price', 1.82, 32, 7, False)}
{panel('After', 'ML score, channel bandit, LP pricing', 4.35, 647, 11, True)}
</div>
<div class="foot"><span>Each dot is one offer. Lit dots bought within 3 months.</span><span>All data simulated</span></div>
</div></body></html>'''
open(f'{D}/cover-a1.html', 'w', encoding='utf-8').write(html)
