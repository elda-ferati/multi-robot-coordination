# V3 — Traffic-Aware Cooperative A* (kandidat, JO version final)

## Çfarë ndryshon realisht?

1. Caktimi i detyrave nga Hungarian merr parasysh koston e rrugës DHE një penalitet për afërsinë me robotë aktivë / destinacione të tyre. Ky penalitet llogaritet mbi rrugën deri te pika e marrjes së pakos.
2. Klasat për ruajtjen e sigurisë dhe zhbllokimit trashëgohen nga `cooperative_simulation_congestion_experimental.py`.
3. Logjika ekzistuese e Hungarian V4 për ndërprerjen e detyrave normale nga urgjentet vazhdon të zbatohet.

Kjo nuk është RL, nuk është implementim PIBT dhe nuk garanton përmirësim. Është një hipotezë algoritmike e verifikueshme.

## Instalimi

Vendos `traffic_aware_v3.py` dhe `benchmark_traffic_v3.py` në ROOT të projektit (aty ku janë `cooperative_vs_astar_benchmark.py` dhe `cooperative_simulation_congestion_experimental.py`). Mos ndrysho asgjë në `src`, `gui.py` ose `main`.

## Kontroll i shpejtë

```
.\.venv\Scripts\python.exe -m py_compile traffic_aware_v3.py benchmark_traffic_v3.py
.\.venv\Scripts\python.exe benchmark_traffic_v3.py --seeds 10 --start-seed 73000
```

## Test i kontrolluar

Nëse testi i shkurtër funksionon:

```
.\.venv\Scripts\python.exe -u benchmark_traffic_v3.py --seeds 100 --start-seed 74000
```

Skriptit nuk i duhet `git commit` para se të krahasohen rezultatet.

Raporti ruhet në `results/traffic_v3/paired_100_from_74000_w1.csv`.

## Interpretimi

`delta_steps = V3 - Stable` (negative = V3 më i shpejtë). Krahaso veçmas suksesin, distancën, detyrat urgjente dhe runtime-in. Nëse V3 ka dështime ose performancë më të keqe, mos e integro në GUI. Një test me 100 seeds është vetëm fazë fillestare. Pengesat ndryshojnë trajektore kur ndryshojnë pozicionet e robotëve.

## Për dorëzimin e datës 8 dhjetor

Ruaj variantin eksperimental 1000/1000 si fallback. Vendimin për V3 merre nga rezultatet e reja. GUI është ende me implementimin ekzistues: nuk pretendohet se V3 është integruar në të.
