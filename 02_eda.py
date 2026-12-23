"""02_eda.py - Statistik deskriptif & visualisasi (EDA)"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
OUT="out"; F=f"{OUT}/fig"
sns.set_theme(style="whitegrid", font_scale=0.95)
p = pd.read_csv(f"{OUT}/panel_artikel_kampanye.csv", parse_dates=["T"])
sl = pd.read_pickle(f"{OUT}/ledger_clean.pkl")

# ---------- A. Deskriptif numerik ----------
num = ["stock","price","days_since_sale","age_days","units_90d","sale_days_90d","units_365d","stock_value","units_lost"]
def desc(s):
    s = s.dropna(); mo = s.mode()
    return pd.Series({"n":len(s),"mean":s.mean(),"median":s.median(),"mode":mo.iloc[0] if len(mo) else np.nan,
        "min":s.min(),"max":s.max(),"range":s.max()-s.min(),"variance":s.var(),"sd":s.std(),
        "Q1":s.quantile(.25),"Q3":s.quantile(.75),"IQR":s.quantile(.75)-s.quantile(.25),
        "skewness":stats.skew(s),"kurtosis(excess)":stats.kurtosis(s)})
D = pd.DataFrame({c:desc(p[c]) for c in num}).T
D.to_csv(f"{OUT}/deskriptif_numerik.csv"); print(D.round(3).to_string())
# ledger level
Dl = pd.DataFrame({c:desc(sl[c]) for c in ["gr","sales","ret","net_sales","stock_end"]}).T
Dl.to_csv(f"{OUT}/deskriptif_ledger.csv")

# ---------- B. Kategorik ----------
cats = {}
for c in ["campaign","prodgroup","proddiv","abc","abc_unit"]:
    t = p[c].value_counts().rename("frekuensi").to_frame(); t["persen"]=t.frekuensi/len(p)*100
    t["laju_event_kerugian"]=p.groupby(c).loss_event.mean(); cats[c]=t; t.to_csv(f"{OUT}/frek_{c}.csv"); print(t.round(3))
camp = p.groupby("campaign").agg(kandidat=("art","size"), event=("loss_event","sum"), laju=("loss_event","mean"),
        unit_hilang=("units_lost","sum"), phantom=("phantom","sum"), nilai_hilang=("loss_value","sum"))
camp.to_csv(f"{OUT}/ringkas_kampanye.csv"); print(camp)

# ---------- C. Visualisasi ----------
# 1 Tren penjualan bulanan + hari kampanye SO
m = sl.set_index("date").net_sales.resample("MS").sum()
fig,ax=plt.subplots(figsize=(9,3.6)); ax.plot(m.index,m.values,marker="o",color="#1f4e79")
for d in ["2024-09-17","2025-08-06","2026-03-10","2026-07-15"]: ax.axvline(pd.Timestamp(d),color="crimson",ls="--",lw=1)
ax.set_title("Unit terjual neto per bulan (garis merah = kampanye stock opname)"); ax.set_ylabel("unit"); fig.tight_layout(); fig.savefig(f"{F}/f01_tren_bulanan.png",dpi=160); plt.close()
# 2 histogram+KDE variabel utama (log1p)
fig,axs=plt.subplots(2,3,figsize=(11,6))
for ax,(c,t) in zip(axs.ravel(),[("stock","Stok sistem"),("price","Harga retail (Rp)"),("days_since_sale","Hari sejak jual terakhir"),("units_90d","Unit terjual 90 hari"),("stock_value","Nilai stok (Rp)"),("units_lost","Unit hilang (event>0)")]):
    s = p[c] if c!="units_lost" else p.loc[p.units_lost>0,c]
    sns.histplot(np.log1p(s.clip(lower=0)),kde=True,ax=ax,color="#2e75b6",bins=35); ax.set_title(t+" (skala log1p)",fontsize=10); ax.set_xlabel("")
fig.tight_layout(); fig.savefig(f"{F}/f02_histogram_kde.png",dpi=160); plt.close()
# 3 boxplot: days since sale & stock by loss_event
fig,axs=plt.subplots(1,3,figsize=(11,3.8))
for ax,(c,t) in zip(axs,[("days_since_sale","Hari sejak jual terakhir"),("units_90d","Unit terjual 90 hari"),("stock","Stok sistem")]):
    sns.boxplot(data=p,x="loss_event",y=np.log1p(p[c].clip(lower=0)),ax=ax,hue="loss_event",palette=["#9dc3e6","#f4b183"],legend=False); ax.set_title(t+" (log1p)",fontsize=10); ax.set_xlabel("Event kerugian (0=tidak, 1=ya)"); ax.set_ylabel("")
fig.tight_layout(); fig.savefig(f"{F}/f03_boxplot_event.png",dpi=160); plt.close()
# 4 bar: laju per kampanye, ProdGroup, ABC
fig,axs=plt.subplots(1,3,figsize=(12,3.8))
camp.laju.plot.bar(ax=axs[0],color="#2e75b6"); axs[0].set_title("Laju event kerugian per kampanye"); axs[0].set_xlabel("kampanye"); axs[0].tick_params(axis="x",rotation=0)
g=p.groupby("prodgroup").loss_event.agg(["mean","size"]); g=g[g["size"]>=100].sort_values("mean"); g["mean"].plot.barh(ax=axs[1],color="#2e75b6"); axs[1].set_title("Laju per ProdGroup (n>=100)"); axs[1].set_ylabel("")
a=p.groupby("abc_unit").loss_event.mean(); a.plot.bar(ax=axs[2],color="#2e75b6"); axs[2].set_title("Laju per kelas ABC (volume)"); axs[2].set_xlabel(""); axs[2].tick_params(axis="x",rotation=15)
for ax in axs: ax.set_ylabel("proporsi event" if ax is axs[0] else ax.get_ylabel())
fig.tight_layout(); fig.savefig(f"{F}/f04_bar_laju.png",dpi=160); plt.close()
# 5 laju vs bin hari sejak jual terakhir & vs riwayat kerugian
p["bin_stale"]=pd.cut(p.days_since_sale,[-1,7,30,90,180,365,5000],labels=["<=7","8-30","31-90","91-180","181-365",">365"])
fig,axs=plt.subplots(1,2,figsize=(10,3.8))
p.groupby("bin_stale",observed=True).loss_event.mean().plot(marker="o",ax=axs[0],color="#c00000"); axs[0].set_title("Laju event vs hari sejak jual terakhir"); axs[0].set_ylabel("proporsi event"); axs[0].set_xlabel("hari")
q=p[p.campaign>1].groupby("prev_loss").loss_event.mean(); q.index=["tanpa riwayat","ada riwayat kerugian"]; q.plot.bar(ax=axs[1],color=["#9dc3e6","#f4b183"]); axs[1].set_title("Laju event vs riwayat kerugian SO sebelumnya"); axs[1].tick_params(axis="x",rotation=0)
fig.tight_layout(); fig.savefig(f"{F}/f05_laju_stale_riwayat.png",dpi=160); plt.close()
# 6 Lorenz kerugian unit (konsentrasi) + Gini
def lorenz(v):
    v=np.sort(np.asarray(v,float)); c=np.cumsum(v)/v.sum(); x=np.arange(1,len(v)+1)/len(v); return np.r_[0,x],np.r_[0,c]
fig,ax=plt.subplots(figsize=(5.2,4.6))
gin={}
for c in [2,3,4]:
    v=p.loc[p.campaign==c,"units_lost"].values; x_,y_=lorenz(v); ax.plot(x_,y_,label=f"kampanye {c}"); gin[c]=1-2*getattr(np,'trapezoid',None)(y_,x_) if hasattr(np,'trapezoid') else np.trapz(y_,x_)
ax.plot([0,1],[0,1],"k--",lw=.8); ax.set_xlabel("proporsi artikel (urut unit hilang naik)"); ax.set_ylabel("proporsi kumulatif unit hilang"); ax.set_title("Kurva Lorenz konsentrasi kerugian"); ax.legend()
fig.tight_layout(); fig.savefig(f"{F}/f06_lorenz.png",dpi=160); plt.close()
pd.Series(gin,name="gini").to_csv(f"{OUT}/gini_kerugian.csv"); print("Gini",gin)
share = {}
for c in [2,3,4]:
    v=np.sort(p.loc[p.campaign==c,"units_lost"].values)[::-1]; share[c]={"top5%":v[:int(len(v)*.05)].sum()/v.sum(),"top10%":v[:int(len(v)*.10)].sum()/v.sum(),"top20%":v[:int(len(v)*.20)].sum()/v.sum()}
pd.DataFrame(share).T.to_csv(f"{OUT}/konsentrasi_kerugian.csv"); print(pd.DataFrame(share).T)
# 7 heatmap korelasi (Spearman)
cc=["stock","price","days_since_sale","age_days","units_90d","sale_days_90d","value_12m","loss_event","units_lost"]
corr=p[cc].corr(method="spearman"); corr.to_csv(f"{OUT}/korelasi_spearman.csv")
fig,ax=plt.subplots(figsize=(7,5.6)); sns.heatmap(corr,annot=True,fmt=".2f",cmap="RdBu_r",center=0,ax=ax,annot_kws={"size":8}); ax.set_title("Korelasi Spearman")
fig.tight_layout(); fig.savefig(f"{F}/f07_korelasi.png",dpi=160); plt.close()
# 8 Dampak cleaning: rata-rata penjualan neto per baris anomali vs normal
fig,ax=plt.subplots(figsize=(5.6,3.8)); a=sl[sl.anomali]; ax.hist(np.log1p(sl.net_sales.clip(lower=0)),bins=40,alpha=.6,label="semua baris",density=True); ax.hist(np.log1p(a.net_sales.clip(lower=0)),bins=40,alpha=.6,label="anomali",density=True,color="crimson"); ax.legend(); ax.set_title("Distribusi unit jual neto/baris (log1p)")
fig.tight_layout(); fig.savefig(f"{F}/f08_anomali.png",dpi=160); plt.close()
print("selesai")
