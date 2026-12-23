"""06_framework_fig.py - Gambar dari hasil framework IRI (HASIL_FRAMEWORK_IRI.xlsx): backtest S3 & kalibrasi"""
import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
sys.path.insert(0,"."); from fw_util import tbl
sns.set_theme(style="whitegrid",font_scale=.9)
bt=tbl("S3_Backtest_Rata2","Kebijakan"); bt=bt[bt.Tipe.str.startswith("Peringkat")].reset_index(drop=True)
short=["Acak","ABC (nilai jual)","Stale-first","Riwayat kerugian","Bayes GP","Bayes+EWMA","Bayes+Stage-2"]
for c in bt.columns[2:]: bt[c]=bt[c].astype(float)
fig,axs=plt.subplots(1,2,figsize=(11,4.2))
cols=["#9aa5b1","#9aa5b1","#9aa5b1","#9aa5b1","#1f6feb","#1f6feb","#1f6feb"]
axs[0].bar(short,bt.AUC,color=cols); axs[0].axhline(.5,color="crimson",ls="--",lw=1); axs[0].set_ylim(.4,.66); axs[0].set_title("AUC deteksi event kerugian (rata-rata K2–K4)"); axs[0].tick_params(axis="x",rotation=35)
for i,v in enumerate(bt.AUC): axs[0].text(i,v+.003,f"{v:.3f}",ha="center",fontsize=8)
w=.27; x=np.arange(len(short))
for k,(c,l,col) in enumerate([("Recall event @20%","event","#1f6feb"),("Recall unit @20%","unit","#e0702b"),("Recall nilai Rp @20%","nilai Rp","#2a9d8f")]):
    axs[1].bar(x+(k-1)*w,bt[c]*100,w,label=l,color=col)
axs[1].set_xticks(x); axs[1].set_xticklabels(short,rotation=35,ha="right"); axs[1].set_ylabel("% tertangkap"); axs[1].set_title("Recall bila 20% artikel diaudit"); axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig("out/fig/f14_framework_backtest.png",dpi=160); plt.close()
cal=tbl("S3_Kalibrasi","Decile risiko")
for c in cal.columns: cal[c]=cal[c].astype(float)
fig,axs=plt.subplots(1,2,figsize=(10,3.9))
axs[0].plot(cal["Rata2 prediksi"]*100,cal["Laju teramati"]*100,"o-",color="#1f6feb"); axs[0].plot([0,80],[0,80],"k--",lw=.7); axs[0].set_xlabel("rata-rata prediksi (%)"); axs[0].set_ylabel("laju teramati (%)"); axs[0].set_title("Kalibrasi pooled K2–K4")
axs[1].bar(cal["Decile risiko"].astype(int),cal["Unit hilang"],color="#e0702b"); axs[1].set_xlabel("desil risiko (10 = tertinggi)"); axs[1].set_ylabel("unit hilang"); axs[1].set_title("Unit hilang per desil risiko")
fig.tight_layout(); fig.savefig("out/fig/f15_framework_kalibrasi.png",dpi=160); plt.close(); print("ok")

# ---------- Diagram alur model hybrid ----------
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig,ax=plt.subplots(figsize=(11,5.6)); ax.set_xlim(0,100); ax.set_ylim(0,56); ax.axis("off")
def box(x,y,w,h,t,c="#dbe8fb",fs=8.2,b=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=c,ec="#1f4e79",lw=1)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,fontweight="bold" if b else "normal",wrap=True)
def arr(x1,y1,x2,y2,t=None,rad=0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=11,lw=1.1,color="#444",connectionstyle=f"arc3,rad={rad}"))
    if t: ax.text((x1+x2)/2,(y1+y2)/2+1.3,t,ha="center",fontsize=7.2,color="#444")
box(1,40,17,12,"Stock ledger SAP\n(GR, sales, retur, TSO/TSI,\nSO & adjustment)\n529.929 baris",c="#eeeeee")
box(23,40,19,12,"STAGE 1\nScreening anomali\nIsolation Forest +\naturan bisnis",c="#fde9d9",b=True)
box(47,40,20,12,"STAGE 2  Peramalan\npermintaan mingguan\nXGBoost + LSTM\n→ stacked meta-learner",c="#e2f0d9",b=True)
box(72,40,26,12,"STAGE 3a  Estimasi kerugian\nBayes Gamma-Poisson\nE[unit hilang], P(selisih)",c="#dbe8fb",b=True)
box(72,20,26,13,"STAGE 3b  Belief 3 keadaan\n(tanpa kerugian / parsial / phantom)\nbukti: k hari tanpa jual, μ",c="#dbe8fb",b=True)
box(40,20,27,13,"Nilai audit POMDP\n(E[unit hilang] + P(phantom)·μ·30 hr)\n× harga retail",c="#fff2cc")
box(8,20,27,13,"Kebijakan greedy value-of-audit\nKelas prioritas P1 (5%) · P2 (5–10%)\nP3 (10–20%) · P4 (sisa)",c="#fff2cc")
box(8,3,35,10,"Targeted stock opname\n(artikel kelas P1–P2 lebih dahulu)",c="#d9ead3",b=True)
box(52,3,40,10,"Label: selisih SO+adjustment [T, T+14 hari]\n→ pembaruan parameter kampanye berikutnya",c="#eeeeee")
arr(18.5,46,22.5,46); arr(42.5,46,46.5,46,"permintaan bersih"); arr(67.5,46,71.5,46,"μ (forecast)")
arr(85,39.5,85,33.5); arr(71.5,26.5,67.5,26.5); arr(39.5,26.5,35.5,26.5); arr(21,19.5,21,13.5); arr(43.5,8,51.5,8); arr(72,10,85,19.5,rad=-.25)
ax.text(86,16.5,"umpan balik",fontsize=7.2,color="#444")
ax.text(60,32,"μ juga masuk\nbukti belief",fontsize=7,color="#444",ha="center"); arr(57,39.5,73,31,rad=.2)
fig.tight_layout(); fig.savefig("out/fig/f16_alur_hybrid.png",dpi=160); plt.close(); print("diagram ok")
