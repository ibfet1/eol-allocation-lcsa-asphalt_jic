"""Collects the numbers plotted in every figure (out/figdata/*.csv) into Figure_data.xlsx, one sheet per panel."""
import glob, os, sys
import pandas as pd

OUT = os.environ.get("OUT", "/home/claude/jcp/submission/")
files = sorted(glob.glob("/home/claude/jcp/out/figdata/*.csv"),
               key=lambda f: (int(os.path.basename(f).split("_")[0][3:]), f))
index = []
with pd.ExcelWriter(OUT + "Figure_data.xlsx") as xw:
    for f in files:
        fig, sheet = os.path.basename(f)[:-4].split("__")
        name = (fig.split("_")[0] + "_" + sheet)[:31]
        df = pd.read_csv(f)
        index.append(dict(sheet=name, figure=fig.split("_")[0].replace("Fig", "Fig. "), content=sheet, rows=len(df)))
        df.to_excel(xw, sheet_name=name, index=False)
    pd.DataFrame(index).to_excel(xw, sheet_name="README", index=False)
print(len(files), "sheets")
