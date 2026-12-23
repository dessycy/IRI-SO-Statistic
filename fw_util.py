import os, pandas as pd
HASIL = os.environ.get("HASIL_PATH", "/mnt/user-data/uploads/HASIL_FRAMEWORK_IRI.xlsx")
def tbl(sheet, key, path=None):
    path = path or HASIL
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    r = next(i for i in range(len(raw)) if key in raw.iloc[i].astype(str).tolist())
    d = raw.iloc[r+1:].copy(); d.columns = [str(c) for c in raw.iloc[r].tolist()]
    d = d.dropna(how="all").reset_index(drop=True); return d
