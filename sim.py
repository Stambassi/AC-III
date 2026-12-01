"""Experimento 2: simulador de politicas de tiering DRAM+HBM (nivel de pagina).

Gera, para cada workload, uma matriz de contagem de acessos [janela x pagina]
(padroes sinteticos inspirados nos workloads reais) e aplica 4 politicas:
  P0  DRAM-first + promocao por limiar fixo   (premissa do AutoNUMA)
  P1  HBM-first  + mesma migracao de P0       (Povoas et al. / Ambix+hmalloc)
  P2  hotness adaptativa, unidade de 2 MB     (MTM / MEMTIS sem split)
  P3  hotness adaptativa, unidade de 4 KB     (MEMTIS com split)
Saida: results.csv (workload,seed,policy,ratio,hit,migcost,waste)
"""
import numpy as np, pandas as pd, time

P = 65536                 # paginas de 4 KB  (footprint simulado = 256 MB)
R = 512                   # paginas de 4 KB por regiao de 2 MB
NR = P // R
T = 100                   # janelas de tempo
A = 2_000_000             # acessos (misses de LLC) por janela
WL = ["stream", "pagerank", "bfs", "ptrchase"]
POL = ["P0", "P1", "P2", "P3"]
RATIOS = [0.125, 0.25, 0.5]   # capacidade HBM / footprint
SEEDS = [1, 2, 3]
THR, MAXMIG = 4, 2048         # limiar fixo (acessos/janela) e teto de paginas migradas/janela


def gen(w, seed):
    rng = np.random.default_rng(seed)
    C = np.zeros((T, P), dtype=np.int32)
    if w == "stream":                       # varredura sequencial, faixa que anda (10 janelas/varredura)
        band = P // 10
        for t in range(T):
            C[t, (np.arange(band) + t * band) % P] = A // band
        return C, np.arange(P)
    if w == "ptrchase":                     # acesso uniforme aleatorio
        p = np.full(P, 1.0 / P)
    else:                                   # grafos: Zipf com paginas quentes espalhadas
        alpha = {"pagerank": 0.9, "bfs": 1.0}[w]
        z = 1.0 / np.arange(1, P + 1) ** alpha
        z /= z.sum()
        p = np.empty(P)
        p[rng.permutation(P)] = z
    order = np.argsort(rng.exponential(1.0, P) / p)   # ordem de first-touch (quentes antes)
    for t in range(T):
        if w == "bfs" and t > 0 and t % 10 == 0:      # BFS: o conjunto quente muda por fases
            sel = rng.choice(P, int(0.3 * P), replace=False)
            p[sel] = rng.permutation(p[sel])
        C[t] = rng.multinomial(A, p)
    return C, order


def migrate(inX, ins, outs, cap, maxmig):
    """Promove ate maxmig itens de 'ins'; remove de 'outs' (mais frios primeiro) se faltar espaco."""
    n = min(len(ins), maxmig, cap)
    free = cap - int(inX.sum())
    nout = max(0, n - free)
    inX[outs[:nout]] = False
    inX[ins[:n]] = True
    return n + nout


def simulate(C, order, cap, pol):
    inH = np.zeros(P, bool)
    inR = np.zeros(NR, bool)
    if pol == "P1":
        inH[order[:cap]] = True
    ema = np.zeros(P)
    hits = tot = mig = 0
    waste = []
    for t in range(T):
        c = C[t]
        hits += int(c[inH].sum()); tot += int(c.sum())
        nh = int(inH.sum())
        if nh:
            waste.append(float(((c == 0) & inH).sum()) / nh)   # paginas na HBM sem nenhum acesso
        ema = 0.8 * ema + c
        if pol in ("P0", "P1"):
            ins = np.flatnonzero((~inH) & (c >= THR)); ins = ins[np.argsort(-c[ins])]
            hp = np.flatnonzero(inH); outs = hp[np.argsort(ema[hp])]
            mig += migrate(inH, ins, outs, cap, MAXMIG)
        elif pol == "P2":
            rc = ema.reshape(NR, R).sum(1)
            want = np.zeros(NR, bool); want[np.argsort(-rc)[:cap // R]] = True
            ins = np.flatnonzero(want & ~inR); ins = ins[np.argsort(-rc[ins])]
            hr = np.flatnonzero(inR); outs = hr[np.argsort(rc[hr])]
            mig += R * migrate(inR, ins, outs, cap // R, max(1, MAXMIG // R))
            inH = np.repeat(inR, R)
        else:  # P3
            want = np.zeros(P, bool); want[np.argsort(-ema)[:cap]] = True
            ins = np.flatnonzero(want & ~inH); ins = ins[np.argsort(-ema[ins])]
            outs = np.flatnonzero(inH & ~want); outs = outs[np.argsort(ema[outs])]
            mig += migrate(inH, ins, outs, cap, MAXMIG)
    hit = hits / tot
    migcost = 2 * mig * 4096 / (tot * 64)    # copia a BW_DRAM/2, normalizada pelo tempo de DRAM
    return hit, migcost, float(np.mean(waste)) if waste else 0.0


if __name__ == "__main__":
    rows, t0 = [], time.time()
    for w in WL:
        for s in SEEDS:
            C, order = gen(w, s)
            for ratio in RATIOS:
                cap = int(ratio * P)
                for pol in POL:
                    h, m, wa = simulate(C, order, cap, pol)
                    rows.append((w, s, pol, ratio, h, m, wa))
            print(f"{w} seed={s} ok ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows, columns=["workload", "seed", "policy", "ratio", "hit", "migcost", "waste"]
                 ).to_csv("results.csv", index=False)
    print("OK -> results.csv. Proximo passo: python3 analyze.py")
