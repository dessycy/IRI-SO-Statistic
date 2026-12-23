"""03_inferensial.py - Sampling, uji hipotesis, regresi logistik, validasi temporal"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import GradientBoostingClassifier
OUT="out"; F=f"{OUT}/fig"; rng=np.random.default_rng(42); sns.set_theme(style="whitegrid", font_scale=.95)
p = pd.read_csv(f"{OUT}/panel_artikel_kampanye.csv", parse_dates=["T"])
R = {}   # ringkasan hasil

# ---------- 1. Sampling: stratified random per kampanye (2-4), Cochran + FPC ----------
z, pp, e = 1.96, 0.5, 0.03
n0 = z**2*pp*(1-pp)/e**2
pop = p[p.campaign>=2]
samp=[]; stratum=[]
for c,g in pop.groupby("campaign"):
    N=len(g); n=int(np.ceil(n0/(1+(n0-1)/N)))
    samp.append(g.sample(n=n, random_state=42)); stratum.append({"kampanye":c,"N":N,"n":n,"fraksi":n/N})
S = pd.concat(samp); st=pd.DataFrame(stratum); st.to_csv(f"{OUT}/sampling_strata.csv",index=False)
R["n0"]=n0; R["N_total"]=len(pop); R["n_total"]=len(S); print(f"n0={n0:.1f}"); print(st)
S.to_csv(f"{OUT}/sampel_inferensial.csv",index=False)
# kelompok ProdGroup kecil digabung
big = p.prodgroup.value_counts(); big = big[big>=100].index
for d in (S,pop): d["pg"]=np.where(d.prodgroup.isin(big), d.prodgroup, "LAINNYA")

res=[]
def add(h,uji,stat,df,pv,eff,efn,ket): res.append(dict(hipotesis=h,uji=uji,statistik=stat,df=df,p_value=pv,ukuran_efek=eff,jenis_efek=efn,keterangan=ket))
def chi(tab):
    c2,pv,df,_=stats.chi2_contingency(tab,correction=False); n=tab.values.sum(); v=np.sqrt(c2/(n*(min(tab.shape)-1))); return c2,pv,df,v
def run(D,tag):
    out={}
    # H0: laju event sama antar kampanye
    t=pd.crosstab(D.campaign,D.loss_event); c2,pv,df,v=chi(t); add(f"H0 kampanye{tag}","Chi-square independensi",c2,df,pv,v,"Cramer's V","laju event berbeda antar kampanye"); out["camp"]=(c2,pv,v)
    # H1: kelas ABC (volume) vs event
    t=pd.crosstab(D.abc_unit,D.loss_event); c2,pv,df,v=chi(t); add(f"H1 ABC-volume{tag}","Chi-square independensi",c2,df,pv,v,"Cramer's V","laju event berbeda antar kelas ABC (volume)")
    a=D.abc_unit.eq("A"); t2=pd.crosstab(a,D.loss_event); OR=(t2.loc[True,1]*t2.loc[False,0])/(t2.loc[True,0]*t2.loc[False,1]); se=np.sqrt((1/t2.values).sum()); ci=np.exp(np.log(OR)+np.array([-1.96,1.96])*se)
    c2b,pvb,dfb,vb=chi(t2); add(f"H1b kelas A vs non-A{tag}","Chi-square 2x2 (+OR)",c2b,dfb,pvb,OR,"Odds ratio",f"95% CI [{ci[0]:.2f}; {ci[1]:.2f}]")
    # H2: riwayat kerugian SO sebelumnya (hanya artikel yang juga kandidat di kampanye sebelumnya)
    H=D[(D.campaign>=2)&(D.prev_candidate==1)]; t=pd.crosstab(H.prev_loss,H.loss_event); c2,pv,df,v=chi(t)
    OR=(t.loc[1,1]*t.loc[0,0])/(t.loc[1,0]*t.loc[0,1]); se=np.sqrt((1/t.values).sum()); ci=np.exp(np.log(OR)+np.array([-1.96,1.96])*se)
    add(f"H2 riwayat kerugian{tag}","Chi-square 2x2 (+OR)",c2,df,pv,OR,"Odds ratio",f"n={len(H)}; laju {t.loc[1,1]/t.loc[1].sum():.3f} vs {t.loc[0,1]/t.loc[0].sum():.3f}; 95% CI [{ci[0]:.2f}; {ci[1]:.2f}]")
    # H3: hari sejak jual terakhir
    a_=D.loc[D.loss_event==1,"days_since_sale"]; b_=D.loc[D.loss_event==0,"days_since_sale"]; U,pv=stats.mannwhitneyu(a_,b_,alternative="two-sided"); auc=U/(len(a_)*len(b_))
    add(f"H3 hari sejak jual{tag}","Mann-Whitney U",U,"-",pv,auc,"AUC/prob. superioritas",f"median event {a_.median():.0f} vs non-event {b_.median():.0f} hari")
    # H3b: stok sistem & penjualan 90 hari
    for col,nm in [("units_90d","unit terjual 90 hr"),("stock","stok sistem")]:
        a_=D.loc[D.loss_event==1,col]; b_=D.loc[D.loss_event==0,col]; U,pv=stats.mannwhitneyu(a_,b_); add(f"H3b {nm}{tag}","Mann-Whitney U",U,"-",pv,U/(len(a_)*len(b_)),"AUC/prob. superioritas",f"median event {a_.median():.0f} vs non-event {b_.median():.0f}")
    # H3c: phantom inventory (hilang >= stok) vs hari sejak jual terakhir (stale >90 hari)
    D=D.assign(stale90=(D.days_since_sale>90).astype(int)); t=pd.crosstab(D.stale90,D.phantom); c2,pv,df,v=chi(t)
    OR=(t.loc[1,1]*t.loc[0,0])/(t.loc[1,0]*t.loc[0,1]); se=np.sqrt((1/t.values).sum()); ci=np.exp(np.log(OR)+np.array([-1.96,1.96])*se)
    add(f"H3c phantom vs stale>90h{tag}","Chi-square 2x2 (+OR)",c2,df,pv,OR,"Odds ratio",f"laju phantom {t.loc[1,1]/t.loc[1].sum():.3f} (stale) vs {t.loc[0,1]/t.loc[0].sum():.3f}; 95% CI [{ci[0]:.2f}; {ci[1]:.2f}]")
    # H4: ProdGroup
    t=pd.crosstab(D.pg,D.loss_event); c2,pv,df,v=chi(t); add(f"H4 ProdGroup{tag}","Chi-square independensi",c2,df,pv,v,"Cramer's V","laju event berbeda antar ProdGroup")
    # H5: konsentrasi - Kruskal Wallis unit hilang antar ABC (event saja)
    ev=D[D.loss_event==1]; k=stats.kruskal(*[g.units_lost.values for _,g in ev.groupby("abc_unit")]); add(f"H5 unit hilang antar ABC (event){tag}","Kruskal-Wallis",k.statistic,ev.abc_unit.nunique()-1,k.pvalue,k.statistic/(len(ev)-1),"epsilon^2","besar kerugian per event berbeda antar ABC")
run(S," [SAMPEL]"); run(pop," [POPULASI]")
RS=pd.DataFrame(res)
# Holm pada famili uji sampel
m=RS.hipotesis.str.contains("SAMPEL"); RS.loc[m,"p_holm"]=multipletests(RS.loc[m,"p_value"],method="holm")[1]
m=RS.hipotesis.str.contains("POPULASI"); RS.loc[m,"p_holm"]=multipletests(RS.loc[m,"p_value"],method="holm")[1]
RS["signifikan(α=0.05,Holm)"]=RS.p_holm<0.05
RS.to_csv(f"{OUT}/hasil_uji_hipotesis.csv",index=False); pd.set_option("display.width",250,"display.max_colwidth",70); print(RS.round(4).to_string())

# ---------- 2. Regresi logistik multivariat (sampel; SE cluster per artikel) ----------
def prep(D):
    D=D.copy()
    D["l_days"]=np.log1p(D.days_since_sale); D["l_u90"]=np.log1p(D.units_90d.clip(lower=0)); D["l_stock"]=np.log1p(D.stock); D["l_age"]=np.log1p(D.age_days)
    D["prev_hist"]=D.prev_loss.fillna(0)*D.prev_candidate.fillna(0); D["price0"]=D.price0.astype(int); D["l_price"]=np.log1p(D.price)
    return D
Sx=prep(S); Px=prep(pop)
f="loss_event ~ l_days + l_u90 + l_stock + l_age + l_price + price0 + prev_hist + C(campaign) + C(abc_unit, Treatment('C'))"
mod=smf.logit(f,data=Sx).fit(disp=0,cov_type="cluster",cov_kwds={"groups":pd.factorize(Sx.art)[0]})
ci=mod.conf_int(); T_=pd.DataFrame({"koef":mod.params,"OR":np.exp(mod.params),"OR_lo":np.exp(ci[0]),"OR_hi":np.exp(ci[1]),"z":mod.tvalues,"p":mod.pvalues})
T_.to_csv(f"{OUT}/regresi_logistik_sampel.csv"); print(T_.round(4)); 
null=smf.logit("loss_event ~ 1",data=Sx).fit(disp=0); lr=2*(mod.llf-null.llf); R["logit"]={"LR":lr,"df":int(mod.df_model),"p_LR":float(stats.chi2.sf(lr,mod.df_model)),"pseudoR2":float(mod.prsquared),"n":int(mod.nobs)}
print(R["logit"])
# Kontrol: model sama pada populasi
modp=smf.logit(f,data=Px).fit(disp=0,cov_type="cluster",cov_kwds={"groups":pd.factorize(Px.art)[0]})
cip=modp.conf_int(); Tp=pd.DataFrame({"koef":modp.params,"OR":np.exp(modp.params),"OR_lo":np.exp(cip[0]),"OR_hi":np.exp(cip[1]),"p":modp.pvalues}); Tp.to_csv(f"{OUT}/regresi_logistik_populasi.csv"); print(Tp.round(4))

# forest plot OR
sel=T_.drop("Intercept"); fig,ax=plt.subplots(figsize=(7.5,4.8)); y=np.arange(len(sel))
ax.errorbar(sel.OR,y,xerr=[sel.OR-sel.OR_lo,sel.OR_hi-sel.OR],fmt="o",color="#1f4e79",capsize=3); ax.axvline(1,color="crimson",ls="--"); ax.set_yticks(y); ax.set_yticklabels([s.replace("C(abc_unit, Treatment('C'))","ABC").replace("C(campaign)","kampanye") for s in sel.index],fontsize=8); ax.set_xscale("log"); ax.set_xlabel("Odds ratio (skala log, 95% CI)"); ax.set_title("Regresi logistik: faktor event kerugian (sampel)")
fig.tight_layout(); fig.savefig(f"{F}/f09_forest_or.png",dpi=160); plt.close()

# ---------- 3. Validasi temporal: latih kampanye 2-3, uji kampanye 4 (populasi) ----------
tr=Px[Px.campaign.isin([2,3])]; te=Px[Px.campaign==4]
mt=smf.logit(f,data=tr.assign(campaign=tr.campaign)).fit(disp=0)
# kampanye sebagai FE tak tersedia utk test -> model tanpa campaign
f2="loss_event ~ l_days + l_u90 + l_stock + l_age + l_price + price0 + prev_hist + C(abc_unit, Treatment('C'))"
mt=smf.logit(f2,data=tr).fit(disp=0); te=te.copy(); te["s_logit"]=mt.predict(te)
feats=["l_days","l_u90","l_stock","l_age","l_price","price0","prev_hist"]
gb=GradientBoostingClassifier(random_state=42,n_estimators=150,max_depth=3,learning_rate=.05,subsample=.8).fit(tr[feats],tr.loss_event); te["s_gb"]=gb.predict_proba(te[feats])[:,1]
te["s_abc"]=te.units_365d.clip(lower=0); te["s_prev"]=te.prev_hist+1e-6*te.units_365d.clip(lower=0); te["s_rand"]=rng.random(len(te))
y=te.loss_event.values; models={"Acak":"s_rand","ABC (volume 12 bln)":"s_abc","Riwayat kerugian SO":"s_prev","Regresi logistik":"s_logit","Gradient Boosting":"s_gb"}
auc={k:roc_auc_score(y,te[v]) for k,v in models.items()}
B=2000; idx=np.arange(len(te)); boots={k:[] for k in models}; dif={k:[] for k in models}
for _ in range(B):
    i=rng.choice(idx,len(idx)); yy=y[i]
    if yy.min()==yy.max(): continue
    a={k:roc_auc_score(yy,te[v].values[i]) for k,v in models.items()}
    for k in models: boots[k].append(a[k]); dif[k].append(a[k]-a["ABC (volume 12 bln)"])
def rec(sc,fr): n=int(len(te)*fr); o=te.assign(s=sc).sort_values("s",ascending=False); return o.units_lost.head(n).sum()/o.units_lost.sum(), o.loss_event.head(n).sum()/o.loss_event.sum()
rows=[]
for k,v in models.items():
    lo,hi=np.percentile(boots[k],[2.5,97.5]); d=np.array(dif[k]); pd_=2*min((d<=0).mean(),(d>=0).mean()) if k!="ABC (volume 12 bln)" else np.nan
    ru,re_=rec(te[v].values,.2); rows.append(dict(model=k,AUC=auc[k],AUC_lo=lo,AUC_hi=hi,selisih_vs_ABC=auc[k]-auc["ABC (volume 12 bln)"],p_bootstrap_vs_ABC=pd_,recall_event_20=re_,recall_unit_20=ru))
V=pd.DataFrame(rows); V.to_csv(f"{OUT}/validasi_temporal_kampanye4.csv",index=False); print(V.round(4).to_string())
# uji AUC logit > 0.5 (Mann-Whitney)
U,pv=stats.mannwhitneyu(te.loc[te.loss_event==1,"s_logit"],te.loc[te.loss_event==0,"s_logit"],alternative="greater"); R["auc_vs_05"]={"AUC":auc["Regresi logistik"],"U":float(U),"p":float(pv)}
# ROC plot
fig,ax=plt.subplots(figsize=(5.4,4.8))
for k,v in models.items(): fpr,tpr,_=roc_curve(y,te[v]); ax.plot(fpr,tpr,label=f"{k} (AUC={auc[k]:.3f})")
ax.plot([0,1],[0,1],"k--",lw=.7); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=7.5); ax.set_title("ROC - uji temporal kampanye 4")
fig.tight_layout(); fig.savefig(f"{F}/f10_roc.png",dpi=160); plt.close()
# kalibrasi desil
te["dec"]=pd.qcut(te.s_logit.rank(method="first"),10,labels=False)+1; cal=te.groupby("dec").agg(prediksi=("s_logit","mean"),teramati=("loss_event","mean"),n=("loss_event","size")); cal.to_csv(f"{OUT}/kalibrasi_desil.csv")
fig,ax=plt.subplots(figsize=(4.8,4.4)); ax.plot(cal.prediksi,cal.teramati,"o-"); ax.plot([0,.6],[0,.6],"k--",lw=.7); ax.set_xlabel("rata-rata prediksi"); ax.set_ylabel("laju teramati"); ax.set_title("Kalibrasi per desil (kampanye 4)")
fig.tight_layout(); fig.savefig(f"{F}/f11_kalibrasi.png",dpi=160); plt.close()
# kekuatan uji: power utk beda proporsi (sampel per kampanye)
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
R["power_h=0.2"]=float(NormalIndPower().power(effect_size=0.2,nobs1=800,alpha=.05,ratio=1))
json.dump(R,open(f"{OUT}/ringkasan_inferensial.json","w"),indent=1,default=float); print(R)
