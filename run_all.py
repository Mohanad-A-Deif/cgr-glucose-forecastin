"""Reproduce every table and figure. Run `python get_data.py` first. About 30-40 minutes on two CPU cores."""
import subprocess, sys
DS = ["iglu", "colas", "dubosson", "hall", "weinstock"]          # "iglu" is the Broll dataset
def run(*a): print(">>", *a, flush=True); subprocess.check_call([sys.executable, *a])
run("repro.py", "colas")                                          # protocol check against the published linear model
run("bench.py", *DS)                                              # benchmark: CGR vs re-estimated linear, seeds 10-19
for d in DS:
    for step in ("timing", "clinical", "cvstats", "ablate"):
        run("exp_paper.py", step, d)
for d in ("colas", "weinstock"):
    run("exp_paper.py", "subjcurve", d)
for s in ("collect.py", "mk_tables.py", "figs.py"):
    run(s)
