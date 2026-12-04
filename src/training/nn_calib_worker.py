"""
nn_calib_worker.py -- the neural net(s) as an objective for calibration V2.

The only process (besides nn_serve) that imports torch. Protocol: one JSON object per stdin line,
one JSON object per stdout line (lines not starting with "{" are ignored by the client).
    -> {"cmd":"windows","id":0,"path":"x.npy"}     raw (N, win, 8) windows, kept in memory
    -> {"cmd":"score","id":0,"rest":[8],"ref":[8],"target":100}
    <- {"ok":true,"probs":[[...]]}   mean softmax of the loaded net(s) on the calibrated windows
    -> {"cmd":"quit"}
First line out is {"ok":true,"labels":[...]} (or {"ok":false,"error":...}).
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))


def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    try:
        import torch
        import nn_serve
        srv = nn_serve.Server(a.model, a.device)
        srv.load()
    except Exception as exc:
        out({"ok": False, "error": f"{type(exc).__name__}: {exc}"}); return 1
    n_win = srv.win_samples
    out({"ok": True, "labels": srv.labels, "win_samples": n_win})
    sets = {}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            q = json.loads(line)
            c = q.get("cmd")
            if c == "quit":
                break
            if c == "windows":
                W = np.load(q["path"]).astype(np.float64)
                if W.shape[1] != n_win:                       # centre-crop / pad to the net's window
                    if W.shape[1] > n_win:
                        s = (W.shape[1] - n_win) // 2
                        W = W[:, s:s + n_win]
                    else:
                        pad = n_win - W.shape[1]
                        W = np.concatenate([np.repeat(W[:, :1], pad, 1), W], 1)
                sets[q["id"]] = W
                out({"ok": True})
            elif c == "score":
                W = sets[q["id"]]
                rest = np.asarray(q["rest"], float); ref = np.asarray(q["ref"], float)
                scale = np.maximum(ref - rest, 1.0)
                X = np.maximum((W - rest) * (float(q["target"]) / scale), 0.0)
                acc = 0.0
                with torch.no_grad():
                    for m in srv.members:
                        Z = ((np.log1p(np.abs(X)) - m.mean) / m.std).astype(np.float32)
                        P = []
                        for i in range(0, len(Z), 512):
                            lg = m.model(torch.from_numpy(Z[i:i + 512]).to(srv.device))
                            P.append(torch.softmax(lg, 1).cpu().numpy())
                        acc = acc + np.vstack(P)
                out({"ok": True, "probs": (acc / len(srv.members)).tolist()})
            else:
                out({"ok": False, "error": f"unknown cmd {c}"})
        except Exception as exc:
            out({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
