"""
01_prepare.py  -  Data loading, cleaning, panel construction
Tugas Besar Pra-UAS Statistics for CS  |  Topik: Inventory Loss Risk / IRI (Brand ABC)
Input : ANON_ALL_DATA_HASIL_ANALISIS.xlsx (sheet SL_RAW, MASTER_RAW)
Output: out/ledger_clean.parquet-like pickle, out/panel_artikel_kampanye.csv, out/cleaning_log.csv
"""
import pandas as pd, numpy as np, os, sys, json
from sklearn.ensemble import IsolationForest

RAW = sys.argv[1] if len(sys.argv) > 1 else "ANON_ALL_DATA_HASIL_ANALISIS.xlsx"
CACHE = "raw.pkl"                      # cache hasil read_excel (file besar, ~50 detik)
OUT = "out"; os.makedirs(OUT, exist_ok=True)

if os.path.exists(CACHE):
    x = pd.read_pickle(CACHE)
else:
    x = pd.read_excel(RAW, sheet_name=["SL_RAW", "MASTER_RAW"]); pd.to_pickle(x, CACHE)

sl = x["SL_RAW"].copy(); ms = x["MASTER_RAW"].copy()
sl.columns = ["art","date","open","gr","sales","ret","tso","tsi","so_m","so_p","adj_p","adjso_p","adjso_m","closepo","close"]
ms.columns = ["art","qty","brand","season_n","season","year","prodcat","proddiv","prodgroup","price"]
SO = ["so_m","so_p","adj_p","adjso_p","adjso_m"]
log = []
def L(step, n, note=""): log.append({"langkah":step,"jumlah":n,"catatan":note})

# ---------- 1. Kualitas dasar ----------
L("Baris ledger mentah", len(sl)); L("Artikel di ledger", sl.art.nunique()); L("Artikel di master", len(ms))
L("Missing value ledger", int(sl.isna().sum().sum()), "tidak ada")
L("Duplikat (artikel,tanggal)", int(sl.duplicated(["art","date"]).sum()), "tidak ada")
L("Kolom CLOSE PO konstan 0", int((sl.closepo!=0).sum()), "kolom tidak informatif -> dibuang")
L("Artikel ledger tidak ada di master", int((~sl.art.isin(ms.art)).sum()))
L("Artikel master harga Rp0", int((ms.price==0).sum()), "nilai (Rp) under-estimate; dipertahankan, diberi flag price0")
sl = sl.drop(columns=["closepo"]).sort_values(["art","date"]).reset_index(drop=True)

# ---------- 2. Rekonstruksi stok & validasi ----------
flow = ["gr","sales","ret","tso","tsi"] + SO
sl["net_flow"] = sl[flow].sum(axis=1)
sl["stock_end"] = sl.groupby("art")["net_flow"].cumsum()
chk = sl.groupby("art")["stock_end"].last().reindex(ms.art).fillna(0).values
L("Validasi stok rekonstruksi vs MASTER QTY (cocok)", int((chk==ms.qty.values).sum()), f"dari {len(ms)} artikel")

# ---------- 3. Deteksi anomali ledger (business rules + Isolation Forest) ----------
sl["net_sales"] = -(sl.sales + sl.ret)                      # unit terjual neto/baris
sl["r_negstock"] = sl.stock_end < 0
sl["r_retgtsales"] = (sl.ret > -sl.sales) & (sl.ret > 0)
sl["r_reversal"] = (sl.ret >= 0.9*(-sl.sales)) & (sl.ret >= 100)
daily_tot = sl.groupby("date")["net_sales"].sum()
med29 = daily_tot.rolling(29, min_periods=10).median().shift(1)
surge = (daily_tot > 1.5*med29)
sl["surge_day"] = sl.date.map(surge).fillna(False)
feat = sl[["gr","sales","ret","tso","tsi"]].copy()
iso = IsolationForest(n_estimators=100, contamination=0.005, random_state=42, n_jobs=-1).fit(feat)
sl["iso_flag"] = iso.predict(feat) == -1
sl["anom_ml_invalid"] = sl.iso_flag & ~sl.surge_day
sl["anomali"] = sl.anom_ml_invalid | sl.r_negstock | sl.r_retgtsales | sl.r_reversal
L("Hari lonjakan pasar (surge-day)", int(surge.sum()), f"{surge.mean():.1%} hari")
L("Flag Isolation Forest (top 0,5%)", int(sl.iso_flag.sum()))
L("...dipertahankan sbg lonjakan valid (surge-day)", int((sl.iso_flag & sl.surge_day).sum()))
L("Rule: stok negatif", int(sl.r_negstock.sum())); L("Rule: retur > penjualan", int(sl.r_retgtsales.sum()))
L("Rule: reversal massal", int(sl.r_reversal.sum()))
L("ANOMALI terkonfirmasi", int(sl.anomali.sum()), f"{sl.anomali.mean():.3%} baris")
# Pembanding: IQR per artikel
q1 = sl.groupby("art")["net_sales"].transform(lambda s: s.quantile(.25)); q3 = sl.groupby("art")["net_sales"].transform(lambda s: s.quantile(.75))
iqr_flag = sl.net_sales > (q3 + 1.5*(q3-q1))
L("Pembanding: IQR per-artikel flag", int(iqr_flag.sum()), f"{iqr_flag.mean():.2%} baris; {int((iqr_flag & sl.surge_day).sum())} jatuh di surge-day (lonjakan valid terbuang)")

# Pembersihan permintaan: winsorize anomali ML; reversal massal dinolkan (hanya utk fitur permintaan)
cap = sl.groupby("art")["net_sales"].transform(lambda s: s.quantile(.99))
sl["demand_clean"] = sl.net_sales.astype(float)
m = sl.anom_ml_invalid; sl.loc[m,"demand_clean"] = np.minimum(sl.loc[m,"net_sales"], cap[m])
sl.loc[sl.r_reversal,"demand_clean"] = 0.0
L("Unit permintaan terpengaruh pembersihan", int(round(sl.net_sales.sum()-sl.demand_clean.sum())), f"{(sl.net_sales.sum()-sl.demand_clean.sum())/sl.net_sales.sum():.3%} dari total unit")
sl["so_net"] = sl[SO].sum(axis=1)

# ---------- 4. Panel artikel x kampanye SO ----------
CAMP = {1:"2024-09-17", 2:"2025-08-06", 3:"2026-03-10", 4:"2026-07-15"}
WIN = 14
ms = ms.set_index("art")
rows = []
prev_loss = {}
for c, d in CAMP.items():
    T = pd.Timestamp(d)
    before = sl[sl.date < T]
    stock = before.groupby("art")["net_flow"].sum()
    cand = stock[stock > 0]
    b = before[before.art.isin(cand.index)]
    last_sale = b[b.net_sales > 0].groupby("art").date.max()
    b90 = b[b.date >= T - pd.Timedelta(days=90)]
    u90 = b90.groupby("art")["demand_clean"].sum()
    d90 = b90[b90.demand_clean > 0].groupby("art").date.nunique()
    b365 = b[b.date >= T - pd.Timedelta(days=365)]
    u365 = b365.groupby("art")["demand_clean"].sum()
    n_tx = b.groupby("art").size()
    gr_tot = b.groupby("art")["gr"].sum()
    df = pd.DataFrame({"art": cand.index, "campaign": c, "T": T, "stock": cand.values})
    df = df.set_index("art")
    df["last_sale"] = last_sale; df["first_gr"] = before.groupby("art").date.min().reindex(df.index)   # transaksi pertama SEBELUM T
    df["days_since_sale"] = (T - df.last_sale).dt.days
    df["never_sold"] = df.last_sale.isna().astype(int)
    df["days_since_sale"] = df.days_since_sale.fillna((T - df.first_gr).dt.days)
    df["age_days"] = (T - df.first_gr).dt.days
    df["units_90d"] = u90.reindex(df.index).fillna(0); df["sale_days_90d"] = d90.reindex(df.index).fillna(0)
    df["units_365d"] = u365.reindex(df.index).fillna(0)
    df["n_tx"] = n_tx.reindex(df.index).fillna(0); df["gr_total"] = gr_tot.reindex(df.index).fillna(0)
    df = df.join(ms[["proddiv","prodgroup","price","year","season"]])
    df["price0"] = (df.price==0).astype(int)
    df["value_12m"] = df.units_365d.clip(lower=0) * df.price
    df["rate_90d"] = df.units_90d.clip(lower=0)/90
    df["cover_days"] = np.where(df.rate_90d>0, df.stock/df.rate_90d, np.nan)
    df["stock_value"] = df.stock*df.price
    # ABC per kampanye. (a) berbasis NILAI (hanya harga>0), (b) berbasis VOLUME unit (semua artikel)
    def abc_class(val, labels_zero):
        v = val.sort_values(ascending=False); cum = v.cumsum()/max(v.sum(),1)
        return pd.Series(np.where(v.values<=0, labels_zero, np.where(cum.values<=0.8,"A", np.where(cum.values<=0.95,"B","C"))), index=v.index)
    pos = df[df.price>0]
    df["abc"] = abc_class(pos.value_12m, "D (tanpa penjualan 12 bln)").reindex(df.index).fillna("Harga Rp0 (tak terklasifikasi)")
    df["abc_unit"] = abc_class(df.units_365d.clip(lower=0), "D (tanpa penjualan 12 bln)").reindex(df.index)
    # label
    win = sl[(sl.date >= T) & (sl.date <= T + pd.Timedelta(days=WIN))]
    corr = win.groupby("art")["so_net"].sum().reindex(df.index).fillna(0)
    df["so_net"] = corr
    df["loss_event"] = (corr < 0).astype(int)
    df["gain_event"] = (corr > 0).astype(int)
    df["units_lost"] = (-corr).clip(lower=0)
    df["phantom"] = ((df.units_lost >= df.stock) & (df.loss_event==1)).astype(int)
    df["loss_value"] = df.units_lost*df.price
    df["prev_loss"] = df.index.map(lambda a: prev_loss.get(a, 0)) if c>1 else np.nan
    df["prev_candidate"] = df.index.map(lambda a: a in prev_loss) if c>1 else np.nan
    prev_loss = {a: int(v) for a, v in df.loss_event.items()}
    rows.append(df.reset_index())
panel = pd.concat(rows, ignore_index=True)
panel["prev_candidate"] = panel.prev_candidate.astype(float)
L("Panel artikel x kampanye (baris)", len(panel), "kandidat = stok sistem > 0 sebelum tanggal SO")
for c in CAMP:
    p = panel[panel.campaign==c]; L(f"  Kampanye {c} ({CAMP[c]})", len(p), f"event kerugian {int(p.loss_event.sum())} ({p.loss_event.mean():.3f}); unit hilang {int(p.units_lost.sum())}; phantom {int(p.phantom.sum())}")
panel.to_csv(f"{OUT}/panel_artikel_kampanye.csv", index=False)
pd.DataFrame(log).to_csv(f"{OUT}/cleaning_log.csv", index=False)
keep = ["art","date","gr","sales","ret","tso","tsi"] + SO + ["net_flow","stock_end","net_sales","demand_clean","surge_day","iso_flag","r_negstock","r_retgtsales","r_reversal","anomali"]
sl[keep].to_pickle(f"{OUT}/ledger_clean.pkl")
sl[sl.anomali][keep].to_csv(f"{OUT}/ledger_baris_anomali.csv", index=False)
daily_tot.to_frame("net_sales").assign(surge=surge).to_csv(f"{OUT}/harian_total_penjualan.csv")
print(pd.DataFrame(log).to_string())
