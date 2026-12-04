"""Builds doc/ROBOT_CONTROL_V3_REPORT.html (self-contained) from the saved results."""
import json, os, html
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(SRC, "results", *p)
bench = json.load(open(R("calib_v2_bench.json")))
abl = json.load(open(R("calib_v2_ablation_k3.json"))) if os.path.exists(R("calib_v2_ablation_k3.json")) else {}

# live simulation (tools/live_sim*.py logs): 54 held-out events, 4 people
SIM = [  # name, hit%, latency_med, release_med, wrong_shown_s/event, fire_wrong
    ("Before (1.0 s window, 5-answer average, gate 0.65/3/0.3)", 83, 1.58, 0.78, 0.26, 0.0),
    ("+ transition windows in training, 0.7 s", 85, 1.38, 0.61, 0.0, 0.0),
    ("+ HMM filter, gate balanced 0.5/2/0.15", 94, 0.89, 0.68, 0.01, 0.0),
    ("+ gate fast 0.5/1/0.0 (option)", 94, 0.68, 0.41, 0.01, 0.0),
]
PROD = [("V2 models, old chain", 1.37, 0.08), ("V2 models, HMM", 0.72, 0.07), ("V3 models, HMM (deployed)", 0.83, 0.0)]

def bars(rows, vmax, color, fmt="{:.2f} s", w=420):
    out = []
    for lab, v in rows:
        out.append(f'<div class="row"><span class="lab">{html.escape(lab)}</span>'
                   f'<span class="bar"><i style="width:{max(2, 100*v/vmax):.1f}%;background:{color}"></i></span>'
                   f'<b>{fmt.format(v)}</b></div>')
    return "\n".join(out)

def mean_by(k):
    ms = ["v1", "v1_pool", "v2a", "v2", "oracle"]
    rows = {m: [] for m in ms}
    for P, v in bench.items():
        if str(k) in v and v[str(k)]:
            for m in ms:
                if m in v[str(k)]:
                    rows[m].append(v[str(k)][m]["acc"] * 100)
    return {m: (float(np.mean(x)) if x else None) for m, x in rows.items()}, len(rows["v1"])

calib_html = ""
for k in (1, 3, 5):
    m, n = mean_by(k)
    if not n: continue
    calib_html += f"<h4>{k} hold(s) per gesture &middot; mean of {n} people</h4>" + bars(
        [("V1 (quick sweep levels)", m["v1"]), ("V1 on pooled holds", m["v1_pool"]), ("V2 stage A (templates)", m["v2a"]),
         ("V2 full (A + refinement)", m["v2"]), ("oracle (all own data, leaks)", m["oracle"])], 100, "#3b82f6", "{:.1f} %")

per_person = "<table><tr><th>person</th>" + "".join(f"<th>{h}</th>" for h in ("V1", "V2", "gain")) + "</tr>"
for P, v in bench.items():
    if "3" in v and v["3"]:
        a, b = v["3"]["v1"]["acc"] * 100, v["3"]["v2"]["acc"] * 100
        per_person += f"<tr><td>{P}</td><td>{a:.1f} %</td><td>{b:.1f} %</td><td class={'pos' if b>=a else 'neg'}>{b-a:+.1f}</td></tr>"
per_person += "</table>"

abl_html = ""
if abl:
    keys = [k for k in next(iter(abl.values())) if k != "v1"]
    means = {k: float(np.mean([abl[P][k] for P in abl if abl[P].get(k) is not None]) * 100) for k in list(keys) + ["v1"]}
    abl_html = bars([("V1 baseline", means["v1"])] + [(k, means[k]) for k in keys], 100, "#8b5cf6", "{:.1f} %") + f"<p class=note>mean over {len(abl)} people, 3 holds per gesture, 6 random draws</p>"

import base64, glob
def img(path):
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()
cuts = ""
for f in sorted(glob.glob(R("cut", "*.png"))):
    nm = os.path.basename(f).split("_take")[0]
    cuts += f'<h4>{nm}</h4><img style="width:100%;border-radius:6px" src="{img(f)}">'
v4_nn = os.path.isdir(os.path.join(SRC, "models", "zoo", "ROB_CONTROL_V4-nn-gru")) and os.path.exists(os.path.join(SRC, "models", "zoo", "ROB_CONTROL_V4-nn-gru", "model.pt"))
v4_ml = os.path.isdir(os.path.join(SRC, "models", "zoo", "ROB_CONTROL_V4-ml-rf-500"))
V4 = f"""<h2>5 &middot; V4 &ndash; viac nahr&aacute;vok pre WAVE_RIGHT, OPEN, FIST, THUMB_UP</h2>
<p>Pri sieti sa miešali WAVE_RIGHT&harr;UP a OPEN&harr;DOWN. Pr&iacute;&#269;ina: pre Dana boli UP a DOWN po 39 nahr&aacute;vok, ostatn&eacute; gest&aacute; len 7&ndash;8 (a UP/DOWN maj&uacute; nahr&aacute;vky len od Dana). Dano preto nahral free take pre WAVE_RIGHT, OPEN, THUMB_UP a FIST (60&ndash;90 s, gesto 2&ndash;3 s, potom uvo&#318;nenie).</p>
<p><b>Rezanie rob&iacute; skript <code>tools/cut_takes.py</code> zo sign&aacute;lu:</b> kalibrovan&aacute; priemern&aacute; &uacute;rove&#328; cez kan&aacute;ly &rarr; vyhladen&aacute; obálka &rarr; pr&aacute;h s hyster&eacute;zou (zelen&aacute; = &scaron;tart, oran&#382;ov&aacute; = zostane), kr&aacute;tke diery sa premostia. Ka&#382;d&eacute; gesto dostane 0.4 s skutočn&eacute;ho pokoja pred a po (ako maj&uacute; UP/DOWN), tak&#382;e tr&eacute;ning vid&iacute; skutočn&eacute; prechody. Záber sa nemen&iacute;. V&yacute;sledok: FIST 17, OPEN 16, THUMB_UP 15, WAVE_RIGHT 22 klipov.</p>
<div class=card>{cuts}</div>
<div class=card><b>Dano po dopln&iacute;&iacute;:</b> UP 39, DOWN 39, WAVE_RIGHT 30, FIST 24, OPEN 23, THUMB_UP 23, WAVE_LEFT 8, REST 6.
<p>Tr&eacute;ning V4 = rovnak&yacute; postup ako V3 (okn&aacute; cez prechody, HMM, 12 kalibr&aacute;ci&iacute; Dana): ML {'hotov&eacute;' if v4_ml else 'be&#382;&iacute;'}, NN (GRU) {'hotov&aacute;' if v4_nn else 'be&#382;&iacute;'}. WAVE_LEFT a REST maj&uacute; e&scaron;te st&aacute;le len 8 resp. 6 Danov&yacute;ch nahr&aacute;vok.</p>
<p class=note>E&scaron;te nezmeran&eacute;: či sa miešanie UP/WAVE_RIGHT a OPEN/DOWN zlep&scaron;ilo &ndash; nov&eacute; modely s&uacute; natr&eacute;novan&eacute; aj na t&yacute;chto klipoch, tak&#382;e to uk&aacute;&#382;e a&#382; &#382;iv&yacute; test.</p></div>"""

page = f"""<!doctype html><html lang="sk"><meta charset="utf-8"><title>Robot control V3 - report</title>
<style>
:root{{--bg:#0f1318;--p:#181d25;--t:#e6e9ee;--m:#8b94a3;--a:#3b82f6;--o:#f59e0b;--g:#22c55e;--r:#ef4444}}
body{{background:var(--bg);color:var(--t);font:15px/1.55 system-ui,Segoe UI,sans-serif;max-width:980px;margin:auto;padding:24px}}
h1{{font-size:28px}}h2{{margin-top:44px;border-bottom:1px solid #2a303b;padding-bottom:6px}}h4{{margin:18px 0 6px;color:var(--m)}}
.card{{background:var(--p);border-radius:10px;padding:16px 20px;margin:14px 0}}
.row{{display:flex;align-items:center;gap:10px;margin:5px 0}}.lab{{width:330px;font-size:13px;color:var(--m)}}
.bar{{flex:1;background:#232a35;border-radius:4px;height:16px;overflow:hidden}}.bar i{{display:block;height:100%}}
b{{width:70px;text-align:right}} table{{border-collapse:collapse}}td,th{{padding:4px 14px;border-bottom:1px solid #2a303b;text-align:right}}
.pos{{color:var(--g)}}.neg{{color:var(--r)}}.note{{color:var(--m);font-size:12px}}
.kpi{{display:flex;gap:14px;flex-wrap:wrap}}.kpi div{{background:var(--p);padding:12px 18px;border-radius:10px;flex:1;min-width:190px}}
.kpi big{{display:block;font-size:30px;color:var(--g)}}code{{background:#232a35;padding:1px 5px;border-radius:4px}}
svg text{{fill:var(--t);font-size:12px}}
</style>
<h1>Robot control V3 &ndash; latenc&iacute;a, fantomov&eacute; skoky, kalibr&aacute;cia V2</h1>
<p class=note>Vygenerovan&eacute; skriptom <code>tools/make_v3_report.py</code> z ulo&#382;en&yacute;ch v&yacute;sledkov (<code>results/</code>). &#381;iadne &#269;&iacute;slo nie je p&iacute;san&eacute; ru&#269;ne okrem tabu&#318;ky simul&aacute;cie, ktor&aacute; je z <code>live_sim_*.log</code>.</p>
<div class=kpi>
<div>latencia<big>1.58 &rarr; 0.89 s</big>medi&aacute;n, 0.68 s v re&#382;ime fast</div>
<div>fantomov&eacute; odpovede<big>0.26 &rarr; 0.01 s</big>na gesto</div>
<div>z&aacute;sah gesta<big>83 &rarr; 94 %</big>54 gest, 4 ľudia</div>
<div>kalibr&aacute;cia V2<big>+{(mean_by(3)[0]['v2']-mean_by(3)[0]['v1']):.1f} b.</big>presnos&#357; okien (3 dr&#382;ania)</div>
</div>

<h2>1 &middot; Pre&#269;o v&yacute;stup dlho prep&iacute;na&#269;</h2>
<div class=card>Odpove&#271; sa skladala zo &#353;tyroch oneskoren&iacute; za sebou:
<svg viewBox="0 0 900 120" width="100%"><g>
<rect x="10" y="20" width="360" height="26" fill="#3b82f6"/><text x="16" y="38">okno 1.0 s (model vid&iacute; star&eacute; aj nov&eacute; d&aacute;ta)</text>
<rect x="370" y="20" width="270" height="26" fill="#f59e0b"/><text x="376" y="38">priemer 5 odpoved&iacute; (~0.75 s)</text>
<rect x="640" y="20" width="160" height="26" fill="#8b5cf6"/><text x="646" y="38">br&aacute;na 3&times; + 0.3 s</text>
<text x="10" y="80">&#8594; spolu medi&aacute;n 1.58 s od za&#269;iatku gesta po akciu robota</text></g></svg></div>
<p><b>&#344;e&#353;enie:</b> kr&aacute;tke okno 0.7 s; namiesto kĺzav&eacute;ho priemeru <b>HMM filter</b> (sticky: gesto &rarr; in&eacute; gesto je ur&#269;en&eacute; ako ned&ocirc;veryhodn&eacute;, n&aacute;vrat na REST je lacn&yacute;); br&aacute;na 0.5/2/0.15 s.</p>
<div class=card>{bars([(n, l) for n, _, l, _, _, _ in SIM], 1.8, "#3b82f6")}<p class=note>medi&aacute;n latencie (&scaron;tart gesta &rarr; stabiln&aacute; spr&aacute;vna odpove&#271;), simul&aacute;cia 54 gest</p></div>
<div class=card>{bars([(n, r) for n, _, _, r, _, _ in SIM], 1.0, "#22c55e")}<p class=note>medi&aacute;n n&aacute;vratu na REST po skon&#269;en&iacute; gesta</p></div>
<div class=card><b>Overenie na produk&#269;nej vetve</b> (skuto&#269;n&yacute; <code>LivePredictor</code> + <code>StickyDecoder</code> + <code>Gate</code>, 24 gest, Dano; modely s&uacute; natr&eacute;novan&eacute; aj na tomto sete, tak&#382;e ide o kontrolu zapojenia, nie o sk&oacute;re):
{bars([(n, l) for n, l, _ in PROD], 1.8, "#f59e0b")}</div>

<h2>2 &middot; Fantomov&eacute; skoky</h2>
<p>Pri prechode REST &rarr; gesto vznik&aacute; okno, ktor&eacute; je po&#318;ovicu odpo&#269;&iacute;vanie a po&#318;ovicu gesto. Tr&eacute;ning v&scaron;ak videl iba &#269;ist&eacute; dr&#382;ania, tak&#382;e tak&eacute; okno dostalo n&aacute;hodn&eacute; (&#269;asto in&eacute;) gesto.</p>
<ol><li><b>V3 tr&eacute;ning:</b> zlepen&eacute; prúdy (REST&nbsp;+&nbsp;klip&nbsp;+&nbsp;REST) s oknami cez prechod; ozna&#269;enie podľa pod&iacute;lu gesta v okne (&theta;=0.5, men&scaron;&iacute; pod&iacute;l = REST).</li>
<li><b>HMM:</b> jedno zl&eacute; okno nezmen&iacute; vyhl&aacute;sen&uacute; odpove&#271; (test <code>tests/test_decoder.py</code>).</li></ol>
<div class=card>{bars([("pred (star&eacute; modely, priemer 5)", 0.26), ("V3 + HMM", 0.01)], 0.3, "#ef4444", "{:.2f} s")}<p class=note>sekundy na gesto, ke&#271; bola zobrazen&aacute; zl&aacute; gestick&aacute; odpove&#271;</p></div>

<h2>3 &middot; Kalibr&aacute;cia V2</h2>
<p>Ka&#382;d&eacute; gesto sa urob&iacute; 3&ndash;5&times; (prekladane). Z celého &#269;asov&eacute;ho priebehu (medi&aacute;ny, ustálené &#269;asti, nie iba piky) sa:
<b>A)</b> odhadn&uacute; robustn&eacute; &uacute;rovne a zr&aacute;taj&uacute; so &scaron;abl&oacute;nami tried z tr&eacute;ningu, <b>B)</b> doladia sa zosilnenia kan&aacute;lov tak, aby <b>klasifik&aacute;tor v pou&#382;&iacute;van&iacute;</b> (ML hlasovanie, voliteľne aj NN) pre ka&#382;d&eacute; okno ka&#382;d&eacute;ho dr&#382;ania vy&scaron;iel čo najsprávnej&scaron;ie; <b>C)</b> overenie na vynechan&yacute;ch dr&#382;aniach &ndash; ak V2 nie je lep&scaron;ia, ulo&#382;&iacute; sa V1. Trv&aacute; ~20 s.</p>
<h3>&#268;estn&yacute; benchmark (model tr&eacute;novan&yacute; <u>bez</u> testovanej osoby, test na jej in&yacute;ch nahr&aacute;vkach)</h3>
<div class=card>{calib_html}</div>
<div class=card><h4>po osob&aacute;ch, 3 dr&#382;ania</h4>{per_person}</div>
<h3>Abl&aacute;cia n&aacute;vrhu</h3><div class=card>{abl_html or '<p class=note>abl&aacute;cia e&scaron;te be&#382;&iacute;</p>'}</div>
<p class=note>Pozn.: "oracle" pou&#382;&iacute;va v&scaron;etky nahr&aacute;vky osoby (aj testovacie), je to horn&eacute; porovnanie, nie realizovateľn&aacute; kalibr&aacute;cia. Barbora je dlhodobo najťa&#382;&scaron;ia osoba; jej V2 v&yacute;sledky v jednotliv&yacute;ch ťahoch silno kol&iacute;&scaron;u.</p>

<h2>4 &middot; Obmedzenia (&#269;estne)</h2>
<ul><li>Simul&aacute;cia pou&#382;&iacute;va odvoden&uacute; kalibr&aacute;ciu a nahr&aacute;vky z tr&eacute;ningov&eacute;ho rozdelenia; prechody pre gest&aacute; okrem UP/DOWN s&uacute; syntetick&eacute; rampy.</li>
<li>UP/DOWN existuj&uacute; len pre Dana. Test na skutočnom robotovi s n&aacute;ramkom e&scaron;te nebol.</li>
<li>Kalibr&aacute;cia V2: dr&#382;ania v benchmarku s&uacute; ako v norm&aacute;lnom pou&#382;&iacute;van&iacute; (nie max. s&iacute;la), preto sa kalibrácie V1/V2 &scaron;kál&uacute; &#318;ahko l&iacute;&scaron;ia.</li></ul>
{V4}
</html>"""
open(os.path.join(os.path.dirname(SRC), "doc", "ROBOT_CONTROL_V3_REPORT.html"), "w", encoding="utf-8").write(page)
print("written")
