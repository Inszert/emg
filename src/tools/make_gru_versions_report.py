"""Builds doc/ROBOT_CONTROL_GRU_VERSIONS_REPORT.html (+ doc/ROBOT_CONTROL_GRU_VERSIONS.md).

    cd src ; $env:PYTHONUTF8=1 ; python tools/make_gru_versions_report.py
    (GRU_EVAL_MOCK=1 -> reads results/gru_versions/eval_mock.json and writes a scratch html only)

Input : results/gru_versions/eval.json   (tools/gru_versions_eval.py -- every GRU version trained by
        its own recipe on one common split and scored on the same held-out recordings)
        results/gru_versions/logs/*.log, split.json, results/gru_versions/commentary.html (optional text)
Output: one self-contained html (inline SVG/CSS/JS, no CDN) and the same numbers as markdown.
Nothing but those two files is written.
"""
import json
import os
import re
import sys

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SRC)
G = lambda *p: os.path.join(SRC, "results", "gru_versions", *p)
MOCK = bool(os.environ.get("GRU_EVAL_MOCK"))
OUT_HTML = os.path.join(ROOT, "doc", "ROBOT_CONTROL_GRU_VERSIONS_REPORT.html") if not MOCK else G("mock_report.html")
OUT_MD = os.path.join(ROOT, "doc", "ROBOT_CONTROL_GRU_VERSIONS.md") if not MOCK else G("mock_report.md")

BANNER = ("TENTO DOKUMENT NIE JE SÚČASŤOU ČLÁNKU. JE TO MIMO ČLÁNKU – INTERNÁ DOKUMENTÁCIA ROBOT CONTROL "
          "(POROVNANIE VERZIÍ GRU).")

COLORS = {"zoo": "#94a3b8", "sv": "#38bdf8", "v1": "#a3e635", "v2": "#facc15", "v3": "#fb923c",
          "v4": "#f472b6", "v4w": "#c084fc"}
NAMES = {"zoo": "bez V", "sv": "s V", "v1": "V1", "v2": "V2", "v3": "V3", "v4": "V4", "v4w": "V4W"}
ORDER = ["zoo", "sv", "v1", "v2", "v3", "v4", "v4w"]
METRICS = ["hit", "correct_pct", "latency_med", "latency_p90", "release_med", "phantom_s", "wrong_shown_s",
           "wrong_fire", "stray_fire", "window_acc", "events"]
LABELS = {"S6": ["FIST", "OPEN", "THUMB_UP", "WAVE_LEFT", "WAVE_RIGHT", "REST"],
          "S8": ["FIST", "OPEN", "THUMB_UP", "WAVE_LEFT", "WAVE_RIGHT", "UP", "DOWN", "REST"]}


def jload(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def nwin(variant, seed=0):
    p = G("logs", f"{variant}_s{seed}.log")
    if not os.path.exists(p):
        return "–"
    txt = open(p, encoding="utf-8").read()
    m = re.findall(r"NN windows (\d+)", txt)
    return f"{int(m[-1]):,}".replace(",", " ") if m else "–"


def recipes():
    ap = "4 455" ; ap8 = "4 585"
    R = {
        "zoo": dict(people="5 (Barbora, Betka, Bruno, Dano, Miso)", gestures="6", ud="✗", old2="–", cal="1 odvodená",
                    trans="✗", clips="✗", win="0,7 s → 0,7 s (42 vz.)",
                    orig="2 873 / 1 / 150 (zoo, LOPO 67,7 %)", params=ap),
        "sv": dict(people="4 (Dano, Betka, Bruno, Miso)", gestures="8", ud="✓", old2="–", cal="1 odvodená",
                   trans="✗", clips="✗", win="0,7 s → 0,7 s (42 vz.)", orig="nebola nasadená", params=ap8),
        "v1": dict(people="4 (Dano, Betka, Bruno, Miso)", gestures="6 + POINT, FINGERS", ud="✗", old2="✓",
                   cal="6 reálnych (orig. 16)", trans="✗", clips="✗", win="0,7 s → 0,7 s (42 vz.)",
                   orig="26 027 / 16 / 150", params=ap8),
        "v2": dict(people="4 (Dano, Betka, Bruno, Miso)", gestures="8", ud="✓", old2="–", cal="6 reálnych (orig. 16)",
                   trans="✗", clips="✗", win="0,7 s → 0,7 s (42 vz.)", orig="28 305 / 16 / 150", params=ap8),
        "v3": dict(people="4 (Dano, Betka, Bruno, Miso)", gestures="8", ud="✓", old2="–", cal="6 reálnych (orig. 12)",
                   trans="✓", clips="✗", win="1,0 s → 0,7 s natiahnuté (60 vz.) ⚠", orig="100 214 / 12 / 150", params=ap8),
        "v4": dict(people="4 (Dano, Betka, Bruno, Miso)", gestures="8", ud="✓", old2="–", cal="6 reálnych (orig. 12)",
                   trans="✓", clips="✓ (70)", win="1,0 s → 0,7 s natiahnuté (60 vz.) ⚠", orig="151 514 / 12 / 150",
                   params=ap8),
        "v4w": dict(people="4 (Dano, Betka, Bruno, Miso)", gestures="8", ud="✓", old2="–", cal="6 reálnych (orig. 12)",
                    trans="✓", clips="✓ (70)", win="0,7 s → 0,7 s (42 vz.)", orig="151 603 / 12 / 150", params=ap8),
    }
    for v in ORDER:
        R[v]["cmpwin"] = nwin(v)
    return R


def stats(vals):
    a = np.asarray([x for x in vals if x is not None], dtype=float)
    if not len(a):
        return {"m": None, "sd": 0.0, "n": 0}
    return {"m": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": int(len(a))}


def main():
    E = jload(G("eval_mock.json" if MOCK else "eval.json"))
    models = E["models"]
    seeds = sorted({int(k.rsplit("_s", 1)[1]) for k in models})
    metrics, conf, replay, mlabels = {}, {}, {}, {}
    for v in ORDER:
        ks = [k for k in models if k.rsplit("_s", 1)[0] == v]
        if not ks:
            continue
        mlabels[v] = models[sorted(ks)[0]]["labels"]
        sets = set()
        for k in ks:
            sets |= set(models[k]["sets"])
        metrics[v] = {}
        conf[v] = {}
        for s in sets:
            metrics[v][s] = {}
            for cfg in E["meta"]["gates"]:
                per = [models[k]["sets"][s][cfg] for k in ks if s in models[k]["sets"]]
                metrics[v][s][cfg] = {m: stats([p.get(m) for p in per]) for m in METRICS}
            tot = {}
            for k in ks:
                if s not in models[k]["sets"]:
                    continue
                for a, row in models[k]["sets"][s]["hmm_balanced"]["confusion"].items():
                    for b, n in row.items():
                        tot.setdefault(a, {}).setdefault(b, 0.0)
                        tot[a][b] += n / len(ks)
            conf[v][s] = tot
        first = sorted(ks)[0]
        replay[v] = models[first].get("replay", {})
    R = recipes()
    def short(r):
        return {"people": "5" if r["people"].startswith("5") else "4", "gestures": r["gestures"].replace(" + POINT, FINGERS", "+2 st."),
                "ud": r["ud"], "cal": "1 odvodená" if "odvodená" in r["cal"] else "6 reálnych",
                "trans": r["trans"], "clips": r["clips"],
                "win": "1,0 → 0,7 ⚠" if r["win"].startswith("1,0") else "0,7 → 0,7"}
    versions = [{"id": v, "name": NAMES[v], "color": COLORS[v], "recipe": R[v], "short": short(R[v])}
                for v in ORDER if v in metrics]
    commentary = ""
    if os.path.exists(G("commentary.html")) and not MOCK:
        commentary = open(G("commentary.html"), encoding="utf-8").read()
    DATA = {
        "versions": versions, "metrics": metrics, "conf": conf, "replay": replay, "model_labels": mlabels,
        "labels": LABELS,
        "meta": {"held": E["meta"]["held"], "events": E["meta"]["events"], "sweep_iso": E["meta"]["sweep_iso"],
                 "seeds": seeds, "train": {"epochs": 60, "k": 6, "repeats": 2}},
    }
    # ------------------------------------------------------------------ html
    v4 = open(os.path.join(SRC, "tools", "make_v4_report.template.html"), encoding="utf-8").read()
    style = v4[v4.index("<style>") + 7:v4.index("</style>")]
    helpers = v4[v4.index("const RM="):v4.index("/* ---------------------------------------------------------------- static bits")]
    tpl = open(os.path.join(SRC, "tools", "make_gru_versions_report.template.html"), encoding="utf-8").read()
    page = (tpl.replace("/*@@STYLE@@*/", style).replace("/*@@HELPERS@@*/", helpers)
            .replace("/*@@DATA@@*/null", json.dumps(DATA, ensure_ascii=False))
            .replace("<!--@@COMMENTARY@@-->", commentary))
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(page)
    print("written", OUT_HTML, f"{len(page) / 1e6:.2f} MB")
    # ------------------------------------------------------------------ markdown
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write(markdown(DATA, R, commentary))
    print("written", OUT_MD)


# ---------------------------------------------------------------------------- markdown
def f(o, d=1, pct=False):
    if not o or o["m"] is None:
        return "–"
    s = f"{o['m']:.{d}f}".replace(".", ",")
    if o["sd"]:
        s += f" ±{o['sd']:.{d}f}".replace(".", ",")
    return s


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def markdown(D, R, commentary):
    M = D["metrics"]
    vs = [v["id"] for v in D["versions"]]
    L = []
    L += [f"# GRU verzie: bez V, s V, V1, V2, V3, V4, V4W – férové porovnanie", "",
          f"> **{BANNER}**", "",
          "Vizuálna verzia s animáciami: `doc/ROBOT_CONTROL_GRU_VERSIONS_REPORT.html`. "
          "Generuje `src/tools/make_gru_versions_report.py` z `src/results/gru_versions/eval.json`. "
          "Slovníček HMM / sticky / brána: `doc/ROBOT_CONTROL_V4_REPORT.html` (sekcia „Slovníček“). "
          "Kalibrácia V1 vs V2: `doc/ROBOT_CONTROL_V4.md` a V4 report, sekcia 4.", ""]
    if commentary:
        txt = re.sub(r"<[^>]+>", "", commentary.replace("</li>", "\n").replace("<li>", "- ")
                     .replace("</p>", "\n\n")).strip()
        L += ["## Zhrnutie", "", txt, ""]
    L += ["## 1. Čo sa porovnáva a ako", "",
          "Sedem verzií tej istej siete (jednovrstvová GRU s pozornosťou, 4 455 parametrov pri 6 triedach, "
          "4 585 pri 8), ktoré sa líšia receptom: dáta, gestá, prechody REST↔gesto, počet kalibrácií, okno.", "",
          "**Prečo sa uložené modely nepoužili.** `ROB_CONTROL_V1…V4W` sú natrénované na všetkom (`--no-cv`), "
          "takže na vlastných nahrávkach by dali zavádzajúco vysoké skóre. Každá verzia sa preto natrénovala znova "
          "svojím receptom na jednom spoločnom tréningovom podsete a vyhodnotila na nahrávkach, ktoré nevidela.", "",
          f"- Vyčlenené: pre Dana, Betku, Bruna a Misa 2 najnovšie pôvodné nahrávky na gesto (UP, DOWN: 8, REST: 1) = "
          f"{D['meta']['held']} nahrávok. Automaticky rezané klipy sa nevyčleňovali; konflikt s tou istou voľnou "
          f"nahrávkou nenastal.",
          f"- Prúdy: REST medzera + klip + REST medzera, 3 poradia. **S6**: 4 ľudia, 6 gest "
          f"({D['meta']['events']['S6']} udalostí); **S8**: Dano, 8 gest vrátane UP/DOWN ({D['meta']['events']['S8']} udalostí). "
          "Každý klip sa v 3 poradiach opakuje, takže udalosti nie sú nezávislé.",
          "- Živá cesta: posledných 0,7 s → preškálovanie na počet vzoriek modelu (42 alebo 60) → kalibrácia → GRU → "
          "dekodér (HMM, alebo kĺzavý priemer 5) → skutočná `engine.Gate` → `tools/live_sim.score_stream`.",
          f"- Tréning všetkých verzií: {D['meta']['train']['epochs']} epoch, {D['meta']['train']['k']} reálnych kalibrácií Dana "
          f"(2 najnovšie nevidia), {D['meta']['train']['repeats']} zlepenia streamov, "
          f"semená {', '.join(map(str, D['meta']['seeds']))}. ± = smerodajná odchýlka medzi semenami. "
          "Pôvodne to bolo 150 epoch a 12–16 kalibrácií; **nie sú to presne tie isté modely ako v robote**.",
          "- Rozdiely do ~2 percentuálnych bodov (a ~0,05 s) sa neradia.", "",
          "**Ako som interpretoval „s V“.** „Bez V“ = recept zoo `nn-gru` (5 ľudí vrátane Barbory, 6 gest bez UP/DOWN, "
          "obyčajné okná 0,7 s, jedna odvodená kalibrácia). „S V“ = tá istá sieť na dátach robotovej verzie "
          "(4 ľudia, 8 gest vrátane UP/DOWN), obyčajné okná, jedna odvodená kalibrácia, bez ďalších vylepšení "
          "(teda „V“ bez čísla, základ pre V1…V4W).", ""]
    # recipes
    L += ["## 2. Recepty", ""]
    keys = [("Dáta (ľudia)", "people"), ("Gestá", "gestures"), ("UP / DOWN", "ud"), ("Dano POINT / FINGERS", "old2"),
            ("Kalibrácie pri tréningu", "cal"), ("Prechody REST↔gesto", "trans"), ("Voľné klipy", "clips"),
            ("Okno NN: tréning → živo", "win"), ("Pôvodne: okien / kalibrácií / epoch", "orig"),
            ("Toto porovnanie: okien (semeno 0)", "cmpwin"), ("Parametre", "params")]
    L += [md_table([""] + [NAMES[v] for v in vs], [[t] + [R[v][k] for v in vs] for t, k in keys]), "",
          "Príkaz V3 NN sa nezachoval; prechody, okno 1,0 s (60 vzoriek) a 12 kalibrácií vyplývajú z logu a `model.json`, "
          "`--stream-repeats 2` je prevzaté z V4. V1 používal staré dáta POINT / FINGERS_IN_HLAFWAY (Dano), ktoré "
          "2026-12-04 nahradili znovu nahrané UP / DOWN; staré súbory sú v `_deleted/`.", ""]
    # main tables
    def main_table(s, cfg):
        cols = [("hit", 0), ("correct_pct", 0), ("latency_med", 2), ("latency_p90", 2), ("release_med", 2),
                ("phantom_s", 2), ("wrong_fire", 2), ("stray_fire", 2), ("window_acc", 0)]
        head = ["Verzia", "udalostí", "zásah %", "správne %", "latencia med s", "latencia p90 s", "návrat REST s",
                "fantóm s/ud.", "zlé výstrely/ud.", "výstrely v pokoji/ud.", "presnosť okien %"]
        rows = []
        for v in vs:
            if s not in M[v]:
                continue
            m = M[v][s][cfg]
            rows.append([NAMES[v], f"{m['events']['m']:.0f}"] + [f(m[k], d) for k, d in cols])
        return md_table(head, rows)
    L += ["## 3. Hlavné výsledky (HMM + vyvážená brána 0,5 / 2 / 0,15 s)", "", "### S6 – 4 ľudia, 6 gest", "",
          main_table("S6", "hmm_balanced"), "", "### S8 – Dano, 8 gest vrátane UP/DOWN", "",
          main_table("S8", "hmm_balanced"), "",
          "Zásah = brána ustálila správne gesto včas. Správne = dominantná ustálená odpoveď počas udalosti. "
          "Latencia = od začiatku gesta po ustálenú správnu odpoveď. Fantóm = sekundy, keď bolo ustálené zlé "
          "gesto okolo udalosti. Presnosť okien = argmax surového výstupu po prvých 0,7 s udalosti.", ""]
    # decoders
    L += ["## 4. Dekodér a brána (S6)", ""]
    cfgs = [("hmm_balanced", "HMM + vyvážená"), ("legacy_balanced", "priemer 5 + vyvážená"),
            ("legacy_oldgate", "priemer 5 + pôvodná brána 0,65/3/0,3")]
    head = ["Verzia"] + [f"{t}: {k}" for _c, t in cfgs for k in ("zásah %", "latencia s", "fantóm s")]
    rows = []
    for v in vs:
        r = [NAMES[v]]
        for c, _t in cfgs:
            m = M[v]["S6"][c]
            r += [f(m["hit"], 0), f(m["latency_med"], 2), f(m["phantom_s"], 2)]
        rows.append(r)
    L += [md_table(head, rows), ""]
    # confusions
    L += ["## 5. Zámeny (S8, Dano, ustálená odpoveď; podiel udalostí)", ""]
    pairs = [("WAVE_RIGHT", "UP"), ("UP", "WAVE_RIGHT"), ("OPEN", "DOWN"), ("DOWN", "OPEN")]
    rows = []
    for v in vs:
        c = D["conf"][v].get("S8")
        if not c:
            continue
        r = [NAMES[v]]
        for a, b in pairs:
            tot = sum((c.get(a) or {}).values())
            r.append(f"{100 * (c.get(a) or {}).get(b, 0) / tot:.0f} %" if tot else "–")
        r.append(f(M[v]["S8"]["hmm_balanced"]["correct_pct"], 0))
        rows.append(r)
    L += [md_table(["Verzia"] + [f"{a} → {b}" for a, b in pairs] + ["správne (všetky gestá) %"], rows), "",
          "Úplné matice sú v HTML reporte (sekcia 5).", ""]
    # deltas
    L += ["## 6. Čo zlepšilo ktorú metriku (S6, HMM + vyvážená)", ""]
    steps = [("zoo", "sv", "bez V → s V", "dáta: 4 ľudia, 8 gest vrátane UP/DOWN"),
             ("sv", "v2", "s V → V2", "okná opakované pod reálnymi kalibráciami Dana"),
             ("v2", "v3", "V2 → V3", "prúdy s prechodmi REST↔gesto (okno NN 1,0 s)"),
             ("v3", "v4", "V3 → V4", "automaticky rezané klipy z voľných nahrávok"),
             ("v4", "v4w", "V4 → V4W", "okno NN 0,7 s"),
             ("v1", "v2", "V1 → V2", "UP/DOWN namiesto POINT/FINGERS (dáta 2 gest)")]
    cols = [("hit", 2, 0), ("correct_pct", 2, 0), ("window_acc", 2, 0), ("latency_med", .05, 2), ("phantom_s", .05, 2),
            ("wrong_fire", .05, 2)]
    higher = {"hit", "correct_pct", "window_acc"}
    rows = []
    for a, b, t, d in steps:
        if a not in M or b not in M:
            continue
        r = [t, d]
        for k, thr, dec in cols:
            A, B = M[a]["S6"]["hmm_balanced"][k], M[b]["S6"]["hmm_balanced"][k]
            if A["m"] is None or B["m"] is None:
                r.append("–")
                continue
            dl = B["m"] - A["m"]
            noise = max(thr, A["sd"] + B["sd"])
            good = dl > 0 if k in higher else dl < 0
            mark = "≈ šum" if abs(dl) < noise else ("↑ lepšie" if good else "↓ horšie")
            r.append(f"{dl:+.{max(1, dec)}f} ({mark})".replace(".", ","))
        rows.append(r)
    L += [md_table(["Krok", "Čo sa zmenilo", "Δ zásah", "Δ správne", "Δ presnosť okien", "Δ latencia s", "Δ fantóm s",
                    "Δ zlé výstrely"], rows), ""]
    # calibration
    L += ["## 7. Dano pod dvoma novšími reálnymi kalibráciami", "",
          f"Kalibrácie: {', '.join(s[:16].replace('T', ' ') for s in D['meta']['sweep_iso'])} – žiadna verzia ich pri "
          "tréningu nevidela. „Správne %“, HMM + vyvážená.", ""]
    rows = []
    for v in vs:
        r = [NAMES[v]]
        for s in ("S6d", "S6sw", "S8", "S8sw"):
            r.append(f(M[v][s]["hmm_balanced"]["correct_pct"], 0) if s in M[v] else "–")
        rows.append(r)
    L += [md_table(["Verzia", "S6 Dano odvodená", "S6 Dano nové reálne", "S8 Dano odvodená", "S8 Dano nové reálne"], rows), "",
          "Čo je „kalibrácia V1 / V2“ (verzia kalibrácie v dialógu) je v `doc/ROBOT_CONTROL_V4.md`, sekcia 4. "
          "Je to iná vec ako „V1 / V2 model“.", ""]
    # window bug
    L += ["## 8. Chyba okna NN vo V3 a V4 a oprava V4W", "",
          "V3 a V4 NN sa trénovali na oknách 1,0 s (60 vzoriek), lebo `run_v4.sh` nemal pri NN `--window 0.7`. Živý robot "
          "berie 0,7 s a preškáluje ich na 60 vzoriek, takže signál je pre sieť natiahnutý ~1,4×. V4W sa trénuje na "
          "0,7 s (42 vzoriek). Toto porovnanie to meria presne tak (V3, V4: tréning 1,0 s, hodnotenie 0,7 s živo; V4W: 0,7 s).", ""]
    L += ["## 9. Čo nie je zmerané", "",
          "- Žiadny živý test na hardvéri (armband + robot) pre žiadnu verziu.",
          "- Nie sú to tie isté modely, aké bežia v robote: kratší tréning, menej kalibrácií, bez vyčlenených nahrávok.",
          "- Veľmi málo vyčlenených udalostí (2 klipy na človeka a gesto, UP/DOWN 8); každý klip je v 3 poradiach, "
          "udalosti nie sú nezávislé, rozdiely do ~2 bodov sa neradia.",
          "- UP/DOWN (S8) iba Dano; nič nehovorí o iných ľuďoch.",
          "- Kalibrácia pri hodnotení je odvodená z tréningového setu (u Dana aj dve novšie reálne), nie živý sweep.",
          "- V1 sa trénoval so starými dátami POINT/FINGERS a v S6 sa hodnotí len na 6 spoločných gestách.",
          "- Variabilita zlepenia prúdov sa nemerala (semená menia iba inicializáciu a poradie dávok).",
          "- Subject-independent skóre tu nie je: všetci hodnotení ľudia sú v tréningu svojimi inými nahrávkami.", "",
          f"> **{BANNER}**", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
