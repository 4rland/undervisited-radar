import json
import math
import os
import sys

LEN = {"Q": 3, "N": 4, "V": 10}
GATE = 0.9


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def base_stats(g):
    dv = [float(x) for x in g["daily_visits"]]
    n = len(dv)
    vis = float(g["visits"])
    mean = sum(dv) / n if n else 0.0
    l1 = dv[-1] if n else 0.0
    l3 = sum(dv[-3:]) / len(dv[-3:]) if n else 0.0
    if n >= 6:
        seg = dv[n - 6:n - 3]
        p3 = sum(seg) / len(seg)
    else:
        p3 = mean
    if n >= 3:
        best = None
        for i in range(0, n - 2):
            w = (dv[i] + dv[i + 1] + dv[i + 2]) / 3.0
            if best is None or w > best:
                best = w
        max3 = best
    else:
        max3 = mean
    maxjump = 0.0
    if n >= 2:
        maxjump = max(dv[i] - dv[i - 1] for i in range(1, n))
    zeros = sum(1 for x in dv if x == 0)
    nz = sum(1 for x in dv if x > 0)
    wnum = 0.0
    wden = 0.0
    for i in range(n):
        w = float((i + 1) ** 2)
        wnum += dv[i] * w
        wden += w
    wr = wnum / wden if wden else 0.0
    favr = float(g["favorites"]) / max(vis, 1.0)
    ses = float(g["avg_session_min"])
    age = float(g["days_since_release"])

    mx = (n - 1) / 2.0
    my = mean
    num = 0.0
    den = 0.0
    for i in range(n):
        num += (i - mx) * (dv[i] - my)
        den += (i - mx) ** 2
    sl = num / den if den != 0 else 0.0

    vals = [math.log(dv[i] + 1.0) for i in range(n)]
    lmy = sum(vals) / n if n else 0.0
    lnum = 0.0
    lden = 0.0
    for i in range(n):
        lnum += (i - mx) * (vals[i] - lmy)
        lden += (i - mx) ** 2
    sln = lnum / lden if lden != 0 else 0.0

    return {
        "dv": dv,
        "n": n,
        "vis": vis,
        "mean": mean,
        "l1": l1,
        "l3": l3,
        "p3": p3,
        "max3": max3,
        "maxjump": maxjump,
        "zeros": zeros,
        "nz": nz,
        "wr": wr,
        "favr": favr,
        "ses": ses,
        "age": age,
        "sl": sl,
        "sln": sln,
        "id": g["id"],
    }


def pct(vals, x):
    if not vals:
        return 0.0
    less = 0
    eq = 0
    for v in vals:
        if v < x:
            less += 1
        elif v == x:
            eq += 1
    return (less + 0.5 * eq) / float(len(vals))


def forward(m, X):
    mu = m["mu"]
    sd = m["sd"]
    w0 = m["w0"]
    w1 = m["w1"]
    w2 = m["w2"]
    z = [(X[k] - mu[k]) / sd[k] for k in range(35)]
    s = m["w3"][0]
    for j in range(16):
        acc = w1[j]
        for k in range(35):
            acc += z[k] * w0[k][j]
        s += math.tanh(acc) * w2[j][0]
    return s


def solve(data, W):
    games = data["games"]
    stats = [base_stats(g) for g in games]

    ratios = [s["l3"] / max(sum(s["dv"][0:3]) / float(len(s["dv"][0:3])) if s["dv"][0:3] else 0.0, 1.0) for s in stats]
    ratios.sort()
    drift = ratios[len(ratios) // 2]

    if drift < 0.90:
        return []

    if drift < 1.06:
        kind = "Q"
    elif drift < 1.30:
        kind = "N"
    else:
        kind = "V"
    model = "v" if kind == "V" else "qn"
    out_len = LEN[kind]

    all_l3 = [s["l3"] for s in stats]
    all_sln = [s["sln"] for s in stats]
    all_l1 = [s["l1"] for s in stats]
    all_vis = [s["vis"] for s in stats]
    all_favr = [s["favr"] for s in stats]
    all_ses = [s["ses"] for s in stats]
    all_comb = [s["l3"] * max(s["sln"], 0.01) * 1000.0 for s in stats]
    all_l3sl = [s["l3"] * (1.0 + s["sln"] * 10.0) for s in stats]

    m = W[model]
    scored = []
    for s in stats:
        vis = s["vis"]
        l3 = s["l3"]
        l1 = s["l1"]
        mean = s["mean"]
        wr = s["wr"]
        sl = s["sl"]
        sln = s["sln"]
        p3 = s["p3"]
        max3 = s["max3"]
        maxjump = s["maxjump"]
        favr = s["favr"]
        ses = s["ses"]
        age = s["age"]

        p_l3 = pct(all_l3, l3)
        p_sl = pct(all_sln, sln)
        comb_v = l3 * max(sln, 0.01) * 1000.0
        p_comb = pct(all_comb, comb_v)
        p_l1 = pct(all_l1, l1)
        p_vis = pct(all_vis, vis)
        p_favr = pct(all_favr, favr)
        p_ses = pct(all_ses, ses)
        l3sl = l3 * (1.0 + sln * 10.0)
        p_l3sl = pct(all_l3sl, l3sl)

        X = [0.0] * 35
        X[0] = math.log(1.0 + max(vis, 0.0))
        X[1] = math.log(1.0 + max(l3, 0.0))
        X[2] = math.log(1.0 + max(l1, 0.0))
        X[3] = math.log(1.0 + max(mean, 0.0))
        X[4] = math.log(1.0 + max(wr, 0.0))
        X[5] = sl / max(mean, 1.0)
        X[6] = sln
        X[7] = math.log(max(l3 / max(p3, 1.0), 1e-6))
        X[8] = math.log(max(l1 / max(l3, 1.0), 1e-6))
        X[9] = math.log(1.0 + max(max3, 0.0))
        X[10] = l3 / max(max3, 1.0)
        X[11] = maxjump / max(mean, 1.0)
        X[12] = favr
        X[13] = ses
        X[14] = math.log(1.0 + max(age, 0.0))
        X[15] = float(s["zeros"])
        X[16] = float(s["nz"])
        X[17] = math.log(1.0 + max(vis, 0.0)) / math.log(1.0 + max(age, 1.0))
        X[18] = p_l3
        X[19] = p_sl
        X[20] = p_comb
        X[21] = p_l1
        X[22] = p_vis
        X[23] = p_favr
        X[24] = p_ses
        X[25] = p_comb
        X[26] = p_l3sl
        X[27] = p_l3 - p_vis
        X[28] = p_sl - p_l3
        X[29] = math.log(1.0 + max(l3, 0.0)) * drift
        X[30] = sln * drift
        X[31] = math.log(1.0 + max(vis, 0.0)) * drift
        comb = math.log(1.0 + max(l3, 0.0)) * (1.0 + max(sln, 0.0))
        X[32] = comb
        X[33] = comb * comb
        X[34] = p_l3 * p_sl

        score = forward(m, X)
        scored.append((-score, s["id"], vis))

    scored.sort()
    res = []
    for neg_s, gid, vis in scored:
        if vis < 25000:
            res.append(gid)
            if len(res) >= out_len:
                break
    return res


def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    W = load_weights()
    ranked = solve(data, W)
    out = {"ranked": ranked}
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out))
    sys.stdout.write(json.dumps(out) + "\n")


def main():
    if len(sys.argv) >= 3:
        process(sys.argv[1], sys.argv[2])
        return
    base = "/input"
    inp = None
    for name in sorted(os.listdir(base)):
        if name.endswith(".in"):
            inp = os.path.join(base, name)
            break
    if inp is None:
        return
    stem = os.path.basename(inp)[:-3]
    out_path = os.path.join("/output", stem + ".out")
    process(inp, out_path)


if __name__ == "__main__":
    main()
