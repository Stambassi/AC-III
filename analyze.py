"""Analise: gera betas.json, tabelas, graficos e o veredito das hipoteses.
Roda sozinho conforme os arquivos existentes: exp1.csv (Exp.1) e results.csv (Exp.2)."""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BW_D, BW_H = 38.0, 256.0          # GB/s: DDR4-2400 dual-channel e HBM2 (citar datasheet/JEDEC)
r = BW_D / BW_H
ORDER = ["stream", "pagerank", "bfs", "sssp", "ptrchase"]


def ci(x):
    x = np.asarray(x, float)
    return 0.0 if len(x) < 2 else stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def exp1():
    d = pd.read_csv("exp1.csv")
    g = d.groupby(["workload", "k"])["time"].agg(["mean", ci]).reset_index()
    base = g[g.k == 0].set_index("workload")["mean"]
    g["slow"] = g["mean"] / g.workload.map(base)
    g["slow_ci"] = g["ci"] / g.workload.map(base)
    g.to_csv("table_exp1.csv", index=False)
    plt.figure(figsize=(6, 4))
    for w in [x for x in ORDER if x in g.workload.unique()]:
        s = g[g.workload == w]
        plt.errorbar(s.k, s.slow, yerr=s.slow_ci, marker="o", capsize=3, label=w)
    plt.xlabel("Instancias STREAM intrusas (k)"); plt.ylabel("Slowdown (x)")
    plt.title("Exp.1: slowdown sob interferencia de banda"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("fig_exp1_slowdown.png", dpi=200); plt.close()
    kmax = g.k.max()
    s3 = g[g.k == kmax].set_index("workload")["slow"]
    ref = s3["stream"] - 1
    beta = {w: float(np.clip((s3[w] - 1) / ref, 0, 1)) for w in s3.index}
    json.dump(beta, open("betas.json", "w"), indent=2)
    print("\n== Exp.1: slowdown (k=%d) e beta ==" % kmax)
    for w in s3.index: print(f"  {w:9s} slowdown={s3[w]:.2f}x  beta={beta[w]:.2f}")
    return beta


def res(beta):
    d = pd.read_csv("results.csv")
    d["beta"] = d.workload.map(beta)
    d = d.dropna(subset=["beta"])
    d["tnorm"] = (1 - d.beta) + d.beta * (d.hit * r + (1 - d.hit) + d.migcost)
    d["speedup"] = 1 / d.tnorm
    agg = d.groupby(["workload", "policy", "ratio"]).agg(
        hit=("hit", "mean"), hit_ci=("hit", ci), waste=("waste", "mean"),
        migcost=("migcost", "mean"), speedup=("speedup", "mean"), spd_ci=("speedup", ci)).reset_index()
    agg.to_csv("table_results.csv", index=False)
    wls = [w for w in ["stream", "pagerank", "bfs", "ptrchase"] if w in d.workload.unique()]
    cols = {"P0": "tab:red", "P1": "tab:orange", "P2": "tab:blue", "P3": "tab:green"}
    # Fig H2/H3: hit ratio x capacidade
    fig, ax = plt.subplots(1, len(wls), figsize=(4 * len(wls), 3.6), sharey=True)
    for a, w in zip(np.atleast_1d(ax), wls):
        for p in cols:
            s = agg[(agg.workload == w) & (agg.policy == p)]
            a.errorbar(s.ratio * 100, s.hit * 100, yerr=s.hit_ci * 100, marker="o", capsize=3, color=cols[p], label=p)
        a.set_title(w); a.set_xlabel("HBM / footprint (%)"); a.grid(alpha=.3)
    np.atleast_1d(ax)[0].set_ylabel("Hit ratio na HBM (%)"); np.atleast_1d(ax)[0].legend()
    plt.tight_layout(); plt.savefig("fig_hit_ratio.png", dpi=200); plt.close()
    # Fig speedup (25%) + limite ideal
    s = agg[agg.ratio == 0.25]
    x = np.arange(len(wls)); wd = 0.18
    plt.figure(figsize=(7, 4))
    for i, p in enumerate(cols):
        v = [s[(s.workload == w) & (s.policy == p)].speedup.iloc[0] for w in wls]
        e = [s[(s.workload == w) & (s.policy == p)].spd_ci.iloc[0] for w in wls]
        plt.bar(x + (i - 1.5) * wd, v, wd, yerr=e, capsize=2, color=cols[p], label=p)
    plt.axhline(1, color="k", lw=.8); plt.xticks(x, wls)
    plt.ylabel("Speedup estimado vs DRAM-only"); plt.title("HBM = 25% do footprint"); plt.legend()
    plt.tight_layout(); plt.savefig("fig_speedup.png", dpi=200); plt.close()
    # Fig H1: limite superior (tudo na HBM)
    ideal = {w: 1 / ((1 - beta[w]) + beta[w] * r) for w in wls}
    plt.figure(figsize=(5, 3.6)); plt.bar(list(ideal), list(ideal.values()), color="tab:purple")
    plt.axhline(1, color="k", lw=.8); plt.ylabel("Speedup maximo HBM/DDR4")
    plt.title("H1: limite superior (Amdahl com beta medido)"); plt.tight_layout()
    plt.savefig("fig_h1_ideal.png", dpi=200); plt.close()
    # Fig H3: desperdicio 2MB x 4KB
    plt.figure(figsize=(6, 3.6))
    for p, c in (("P2", "tab:blue"), ("P3", "tab:green")):
        v = [agg[(agg.workload == w) & (agg.policy == p) & (agg.ratio == 0.25)].waste.iloc[0] * 100 for w in wls]
        plt.bar(np.arange(len(wls)) + (0.2 if p == "P3" else -0.2), v, 0.4, color=c, label=p)
    plt.xticks(range(len(wls)), wls); plt.ylabel("Paginas da HBM sem acesso (%)"); plt.legend()
    plt.title("Desperdicio de capacidade (25%)"); plt.tight_layout(); plt.savefig("fig_waste.png", dpi=200); plt.close()

    # Vereditos
    print("\n== H1 (ordem esperada: stream > pagerank > bfs > ptrchase; ptrchase <= 1.15x) ==")
    for w in sorted(ideal, key=ideal.get, reverse=True): print(f"  {w:9s} speedup max = {ideal[w]:.2f}x")
    ok = all(ideal[a] >= ideal[b] for a, b in [("stream", "pagerank"), ("pagerank", "bfs"), ("bfs", "ptrchase")] if a in ideal and b in ideal)
    print("  H1:", "CONFIRMADA" if ok and ideal.get("ptrchase", 1) <= 1.15 else "REFUTADA/PARCIAL")

    def diff(pa, pb, w, ratio):
        a = d[(d.workload == w) & (d.policy == pa) & (d.ratio == ratio)].sort_values("seed").hit.values
        b = d[(d.workload == w) & (d.policy == pb) & (d.ratio == ratio)].sort_values("seed").hit.values
        x = (a - b) * 100
        return x.mean(), ci(x)

    for name, pa, pb, ws in (("H2: P1 - P0 (HBM-first vs DRAM-first)", "P1", "P0", wls),
                             ("H3: P3 - P2 (4KB adaptativo vs 2MB)", "P3", "P2", [w for w in wls if w in ("pagerank", "bfs")])):
        print(f"\n== {name}, diferenca de hit ratio em p.p. (criterio: >= 2 p.p. e IC95% > 0) ==")
        for ratio in (0.125, 0.25, 0.5):
            for w in ws:
                m, c = diff(pa, pb, w, ratio)
                v = "confirma" if (m >= 2 and m - c > 0) else "refuta"
                print(f"  ratio={ratio:5.3f} {w:9s} dif={m:+6.2f} +/- {c:5.2f} p.p. -> {v}")


if __name__ == "__main__":
    beta = None
    if os.path.exists("exp1.csv"):
        beta = exp1()
    elif os.path.exists("betas.json"):
        beta = json.load(open("betas.json"))
    if os.path.exists("results.csv") and beta:
        res(beta)
    print("\nArquivos gerados: table_*.csv, fig_*.png, betas.json")
