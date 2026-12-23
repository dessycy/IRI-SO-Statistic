"""05_dashboard.py - Membuat dashboard HTML mandiri (data diagregasi & ditanam di file) dari out/*.csv"""
import pandas as pd, numpy as np, json
import sys
O="out"
HASIL=sys.argv[1] if len(sys.argv)>1 else "HASIL_FRAMEWORK_IRI.xlsx"   # file hasil framework (sheet Daftar_Audit_Prioritas)
p=pd.read_csv(f"{O}/panel_artikel_kampanye.csv")
p["pg"]=np.where(p.prodgroup.isin(p.prodgroup.value_counts()[lambda s:s>=300].index),p.prodgroup,"LAINNYA")
p["stale"]=pd.cut(p.days_since_sale,[-1,7,30,90,180,365,5000],labels=["≤7","8–30","31–90","91–180","181–365",">365"])
def agg(d):
    r=lambda x:round(float(x),4)
    k=dict(n=len(d),event=int(d.loss_event.sum()),laju=r(d.loss_event.mean()),unit=int(d.units_lost.sum()),phantom=int(d.phantom.sum()),nilai=int(d.loss_value.sum()))
    g=lambda c,order=None:[[str(i),r(x.loss_event.mean()),len(x),int(x.units_lost.sum()),r(x.phantom.mean())] for i,x in d.groupby(c,observed=True)]
    abc=[a for a in g("abc_unit") if a[0][0] in "ABC" ]+[a for a in g("abc_unit") if a[0][0]=="D"]
    abc=sorted(abc,key=lambda a:a[0]); grp=sorted(g("pg"),key=lambda a:-a[1])
    return dict(k=k,abc=abc,grp=grp,stale=g("stale"))
S={"all":agg(p[p.campaign>=1])}
for c in (1,2,3,4): S[str(c)]=agg(p[p.campaign==c])
lor={}
for c in (2,3,4):
    v=np.sort(p.loc[p.campaign==c,"units_lost"].clip(lower=0).values); cum=np.r_[0,np.cumsum(v)/v.sum()]; x=np.linspace(0,1,len(cum))
    i=np.linspace(0,len(cum)-1,60).astype(int); lor[str(c)]=[[round(float(x[j]),3),round(float(cum[j]),3)] for j in i]
gini=pd.read_csv(f"{O}/gini_kerugian.csv").set_index("Unnamed: 0")["gini"].round(3).to_dict() if "Unnamed: 0" in pd.read_csv(f"{O}/gini_kerugian.csv").columns else {}
conc=pd.read_csv(f"{O}/konsentrasi_kerugian.csv").round(3).values.tolist()
V=pd.read_csv(f"{O}/validasi_temporal_kampanye4.csv").round(3)[["model","AUC","recall_event_20","recall_unit_20"]].values.tolist()
C=pd.read_csv(f"{O}/kalibrasi_desil.csv").round(3)[["prediksi","teramati"]].values.tolist()
rg=pd.read_csv(f"{O}/regresi_logistik_sampel.csv",index_col=0).drop("Intercept")
nm={"C(campaign)[T.3]":"Kampanye 3 vs 2","C(campaign)[T.4]":"Kampanye 4 vs 2","C(abc_unit, Treatment('C'))[T.A]":"ABC A vs C","C(abc_unit, Treatment('C'))[T.B]":"ABC B vs C","C(abc_unit, Treatment('C'))[T.D (tanpa penjualan 12 bln)]":"ABC D vs C","l_days":"log hari sejak jual","l_u90":"log unit jual 90 hr","l_stock":"log stok","l_age":"log umur","l_price":"log harga","price0":"Harga Rp0","prev_hist":"Riwayat kerugian"}
OR=[[nm[i],round(r.OR,2),round(r.OR_lo,2),round(r.OR_hi,2),round(r.p,4)] for i,r in rg.iterrows()]
au=pd.read_excel(HASIL,sheet_name="Daftar_Audit_Prioritas",header=7)
au.columns=["rank","kelas","art","div","grp","harga","stok","hari","dem","pev","pph","eu","nilai","er"]
au=au.sort_values("rank")
rows=[[int(r.rank),r.kelas,r.art,r.div,r.grp,int(r.harga),int(r.stok),int(r.hari),round(float(r.dem),3),round(float(r.pev),3),round(float(r.pph),3),round(float(r.eu),2),round(float(r.nilai)),round(float(r.er))] for r in au.itertuples()]
cs=au.er.cumsum()/au.er.sum()  # urut rank (nilai audit POMDP)
ii=np.unique(np.linspace(0,len(au)-1,80).astype(int)); gain=[[0,0]]+[[round((i+1)/len(au),4),round(float(cs.iloc[i]),4)] for i in ii]
cls=[[k[:2],float(g.er.sum()),len(g)] for k,g in au.groupby("kelas")]; cls.sort()
B=dict(n=len(au),eu=float(au.eu.sum()),er=float(au.er.sum()),sh=float(au[au.kelas.str[:2].isin(["P1","P2"])].er.sum()/au.er.sum()),ph=int((au.pph>0.5).sum()),gain=gain,cls=cls)
data=dict(S=S,lor=lor,conc=conc,V=V,C=C,OR=OR,A=rows,B=B)
html=open("dash_template.html",encoding="utf-8").read().replace("__DATA__",json.dumps(data,ensure_ascii=False,separators=(",",":")))
open("dashboard_insight_iri.html","w",encoding="utf-8").write(html); print(len(html)); print(gini)
