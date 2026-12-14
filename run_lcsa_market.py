"""Run FORM/SORM and joint probabilities for one market (argument), excluding the binder-bank pair G-WR vs D-WR
(reliability index above 7 for GWP; covered by the LCA analysis)."""
import sys, pickle
import pandas as pd
from run_lcsa import run_form, run_joint, PAIRS

mkt = sys.argv[1]
OUT = sys.argv[2]
pairs = [p for p in PAIRS if p != ("GWR", "DWR")]
fdf, store = run_form(markets=(mkt,), pairs=pairs)
fdf.to_csv(f"{OUT}/form_pairs_{mkt}.csv", index=False)
pickle.dump({k: dict(beta=v["beta"], p_sorm=v["p_sorm"], u=v["u"], alpha2=v["alpha2"], ok=v["ok"], tie=v["tie"])
             for k, v in store.items()}, open(f"{OUT}/form_store_{mkt}.pkl", "wb"))
jdf = run_joint(store, markets=(mkt,), pairs=pairs)
jdf.to_csv(f"{OUT}/joint_{mkt}.csv", index=False)
pickle.dump({k: dict(beta=v["beta"], p_sorm=v["p_sorm"], u=v["u"], alpha2=v["alpha2"], ok=v["ok"], tie=v["tie"])
             for k, v in store.items()}, open(f"{OUT}/form_store_{mkt}.pkl", "wb"))
print("done", mkt, len(fdf), len(jdf))
