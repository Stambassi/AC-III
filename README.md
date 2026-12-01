# Kit de experimentos (WSL2, i7-7700)
Ordem de execucao:
1. bash exp1.sh            # ~30-40 min (QUICK=1 para teste de ~8 min) -> exp1.csv
2. python3 analyze.py      # gera betas.json + fig_exp1_slowdown.png
3. python3 sim.py          # ~30 s -> results.csv
4. python3 analyze.py      # tabelas, figuras e veredito H1/H2/H3
