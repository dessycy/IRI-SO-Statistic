"""07_framework_uji.py - Uji signifikansi aproksimatif atas hasil backtest framework IRI (tanpa skor per-artikel)
Metode: Hanley-McNeil untuk SE AUC per kampanye, gabungan inverse-variance (efek tetap) K2-K4,
uji selisih tak-berpasangan (KONSERVATIF: mengabaikan korelasi skor antar kebijakan pada artikel yang sama),
Wilson CI + uji binomial untuk recall event @20%."""
import sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0,"."); from fw_util import tbl
pk=tbl("S3_Backtest_PerKampanye","Kebijakan"); pk=pk[pk.Tipe.str.startswith("Peringkat")].copy()
for c in pk.columns[3:]: pk[c]=pk[c].astype(float)
pk["Kampanye"]=pk.Kampanye.astype(int)
N={2:3239,3:3405,4:3379}; E={2:701,3:515,4:388}
short={"Random (sampling acak)":"Acak","ABC-based (nilai penjualan 12 bln)":"ABC (nilai jual)","Stale-first (hari sejak jual terakhir)":"Stale-first","Riwayat kerugian SO sebelumnya (heuristik frekuentis)":"Riwayat kerugian","Bayes Gamma-Poisson saja (tanpa bukti permintaan)":"Bayes GP","Bayes + bukti permintaan EWMA":"Bayes+EWMA","Bayes + bukti permintaan Stage-2 (stacked forecast)":"Bayes+Stage-2"}
def hm(A,n1,n2):
    Q1=A/(2-A); Q2=2*A*A/(1+A); return np.sqrt((A*(1-A)+(n1-1)*(Q1-A*A)+(n2-1)*(Q2-A*A))/(n1*n2))
rows={}
for pol,g in pk.groupby("Kebijakan"):
    A=[];S=[];cap=0
    for _,r in g.iterrows():
        c=r.Kampanye; n1=E[c]; n2=N[c]-E[c]; A.append(r.AUC); S.append(hm(r.AUC,n1,n2)); cap+=round(r["Recall event @20%"]*E[c])
    A=np.array(A);S=np.array(S);w=1/S**2; Ap=(A*w).sum()/w.sum(); Sp=np.sqrt(1/w.sum())
    rows[short[pol]]=dict(AUC_gab=Ap,SE=Sp,CI_lo=Ap-1.96*Sp,CI_hi=Ap+1.96*Sp,z_vs_05=(Ap-.5)/Sp,p_vs_05=2*stats.norm.sf(abs((Ap-.5)/Sp)),cap=cap)
R=pd.DataFrame(rows).T
tot=sum(E.values())
R["recall_event20"]=R.cap/tot
def wil(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h,c+h
R["rec_lo"]=[wil(k,tot)[0] for k in R.cap]; R["rec_hi"]=[wil(k,tot)[1] for k in R.cap]
R["p_rec_vs_20"]=[stats.binomtest(int(k),tot,0.2).pvalue for k in R.cap]
R.round(4).to_csv("out/framework_uji_per_kebijakan.csv")
pairs=[("Bayes GP","Acak"),("Bayes GP","ABC (nilai jual)"),("Bayes GP","Riwayat kerugian"),("Bayes+Stage-2","Bayes GP"),("Bayes+EWMA","Bayes GP")]
out=[]
for a,b in pairs:
    d=R.loc[a,"AUC_gab"]-R.loc[b,"AUC_gab"]; se=np.hypot(R.loc[a,"SE"],R.loc[b,"SE"]); z=d/se
    ka,kb=R.loc[a,"cap"],R.loc[b,"cap"]; p1,p2=ka/tot,kb/tot; pp=(ka+kb)/(2*tot); zr=(p1-p2)/np.sqrt(pp*(1-pp)*2/tot)
    out.append(dict(pembanding=f"{a} vs {b}",selisih_AUC=d,z_AUC=z,p_AUC=2*stats.norm.sf(abs(z)),selisih_recall=p1-p2,z_recall=zr,p_recall=2*stats.norm.sf(abs(zr))))
P=pd.DataFrame(out); P.round(4).to_csv("out/framework_uji_selisih.csv",index=False)
pd.set_option("display.width",200); print(R.round(4).to_string()); print(P.round(4).to_string())
