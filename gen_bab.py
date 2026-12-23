"""gen_bab.py - membuat 04b_laporan_bab_I-V.py (format Bab I-V) dari 04_laporan.py dengan menata ulang segmen."""
import re
L=open("04_laporan.py",encoding="utf-8").read().split("\n")
idx=lambda pat:next(i for i,l in enumerate(L) if l.startswith(pat))
iS=idx("# ===== SAMPUL"); iR=idx("# ===== RINGKASAN"); iB1=idx("# ===== BAB 1"); iLam=idx("# ===== LAMPIRAN")
prelude="\n".join(L[:iS]); cover="\n".join(L[iS:iR]); ring="\n".join(L[iR:iB1]); lamp="\n".join(L[iLam:])
# --- segmentasi badan pada H( tingkat atas
body=L[iB1:iLam]; segs={}; cur=None; order=[]
for l in body:
    m=re.match(r'^H\("([^"]+)"(?:,(\d))?\)',l)
    if m:
        cur=m.group(1); segs[cur]=[l]; order.append(cur)
    elif cur: segs[cur].append(l)
def seg(key,new=None,lvl=2):
    lines=[x for x in segs[key] if not x.startswith("doc.add_page_break")]
    if new: lines[0]=f'H("{new}",{lvl})'
    return "\n".join(lines)
H1=lambda t:f'doc.add_page_break()\nH("{t}")'
def sub(t,l=2): return f'H("{t}",{l})'
# ====== konten baru ======
bab2='''
H("2.1 Inventory Record Inaccuracy dan Phantom Inventory",2)
P("Inventory Record Inaccuracy (IRI) adalah selisih antara jumlah barang yang tercatat di sistem dan jumlah fisik yang sebenarnya ada. Studi empiris pada ritel besar melaporkan bahwa ketidakakuratan catatan bersifat meluas dan tidak terbatas pada toko tertentu (DeHoratius & Raman, 2008). Penyebabnya mencakup kegagalan eksekusi transaksi di lapangan seperti salah scan, penerimaan dan pengiriman yang tidak tercatat lengkap, retur dan transfer yang salah posting (Raman, DeHoratius & Ton, 2001), serta pencurian, kerusakan, dan barang yang salah tempat.")
P("Salah satu bentuk IRI yang paling merugikan adalah phantom inventory, yaitu kondisi ketika sistem mencatat stok positif tetapi barang fisik tidak ada. Sistem tidak memicu replenishment karena menganggap barang masih tersedia, sehingga terjadi stockout semu dan penjualan hilang. Barang yang tidak terjual dalam waktu lama padahal tercatat berstok menjadi indikasi yang wajar untuk dicurigai sebagai phantom. Pada penelitian ini phantom dioperasionalkan sebagai event kerugian dengan jumlah unit hilang yang sama atau lebih besar dari stok sistem.")
H("2.2 Stock Opname, Cycle Counting, dan Prioritisasi Audit",2)
P("Stock opname (SO) adalah penghitungan fisik persediaan untuk mengoreksi catatan sistem. SO menyeluruh (blanket count) memerlukan waktu dan tenaga besar, sehingga banyak perusahaan memakai cycle counting atau targeted stock opname yang menghitung subset artikel secara bergilir atau berdasarkan risiko. Efektivitasnya bergantung pada kriteria pemilihan subset tersebut.")
P("Kriteria yang umum dipakai adalah klasifikasi ABC berdasarkan prinsip Pareto: artikel kelas A (kumulatif sekitar 80% nilai atau volume penjualan) dihitung lebih sering daripada kelas B dan C. Heuristik lain meliputi riwayat selisih pada SO sebelumnya dan lama barang tidak bergerak. Kelemahan heuristik ini adalah ia tidak memperhitungkan peluang kerugian secara probabilistik, dan hubungannya dengan kerugian jarang diuji secara statistik pada data operasional riil.")
H("2.3 Deteksi Anomali pada Data Transaksi",2)
P("Data ledger persediaan memuat transaksi tidak wajar akibat salah input, reversal massal, atau stok negatif, tetapi juga memuat lonjakan penjualan yang valid akibat promosi atau musim belanja. Aturan outlier univariat seperti IQR berisiko menandai lonjakan valid sebagai anomali. Isolation Forest (Liu, Ting & Zhou, 2008) mengisolasi observasi dengan partisi acak: observasi yang jarang dan berbeda terisolasi dengan sedikit partisi sehingga mendapat skor anomali tinggi. Penelitian ini mengombinasikannya dengan aturan bisnis dan penyaringan hari lonjakan pasar agar lonjakan yang valid tidak terbuang.")
H("2.4 Peramalan Permintaan: XGBoost dan LSTM",2)
P("Ekspektasi permintaan diperlukan untuk menilai apakah ketiadaan penjualan wajar atau mencurigakan. XGBoost (Chen & Guestrin, 2016) adalah implementasi gradient boosting pada pohon keputusan yang efisien dan kuat untuk data tabular berfitur banyak, seperti lag permintaan, rata-rata bergulir, dan atribut artikel. Long Short-Term Memory (Hochreiter & Schmidhuber, 1997) adalah jaringan saraf rekuren dengan mekanisme gerbang yang menangkap dependensi jangka panjang pada deret waktu. Keduanya dapat digabung dengan stacking, yaitu meta-learner yang memberi bobot pada prediksi tiap model. Akurasi dinilai dengan MAE, RMSE, WAPE, dan bias.")
H("2.5 Estimasi Bayes Gamma-Poisson dan POMDP",2)
P("Jumlah unit hilang per artikel merupakan data cacah dengan banyak nol dan sebaran miring, sehingga dimodelkan dengan distribusi Poisson yang lajunya mengikuti prior Gamma. Pasangan ini bersifat konjugat: posteriornya tetap Gamma dan distribusi prediktifnya berupa binomial negatif, sehingga E[unit hilang] dan probabilitas selisih dapat dihitung dalam bentuk tertutup, sekaligus menyusutkan estimasi artikel berdata sedikit ke laju umum.")
P("Partially Observable Markov Decision Process (POMDP) memodelkan pengambilan keputusan ketika keadaan sebenarnya tidak teramati langsung (Kaelbling, Littman & Cassandra, 1998). Dalam konteks ini, keadaan stok fisik artikel (tanpa kerugian, parsial, phantom) tersembunyi, dan bukti seperti lama tidak terjual memperbarui belief. Keputusan yang diambil adalah artikel mana yang diaudit. Penyelesaian POMDP penuh sangat mahal, sehingga penelitian ini memakai pendekatan greedy satu langkah berbasis value-of-audit.")
H("2.6 Metode Evaluasi dan Uji Statistik",2)
P("Kemampuan membedakan artikel berkerugian dinilai dengan Area Under ROC Curve (AUC) dan recall pada anggaran audit tertentu (misalnya 20% artikel). Galat baku AUC dapat didekati dengan rumus Hanley dan McNeil (1982), sedangkan perbandingan AUC berpasangan dapat memakai uji DeLong, DeLong dan Clarke-Pearson (1988). Untuk data kategorik dipakai uji chi-square dan ukuran efek Cramér’s V; untuk variabel numerik menjulur dipakai Mann-Whitney dan Kruskal-Wallis; untuk efek simultan dipakai regresi logistik dengan odds ratio. Karena beberapa hipotesis diuji bersamaan, p-value dikoreksi dengan metode Holm (1979). Ukuran sampel ditentukan dengan rumus Cochran (1977) dengan koreksi populasi hingga.")
'''
kerangka='''
P("Kerangka pemikiran penelitian: data stock ledger dibersihkan dan dibentuk menjadi panel artikel × kampanye SO; panel dideskripsikan dan dieksplorasi (EDA) untuk melihat pola yang berkaitan dengan F1–F5; hipotesis diuji secara inferensial; model prediktif dan framework hybrid dievaluasi secara temporal terhadap heuristik; seluruh bukti digabungkan untuk menilai keselarasan dengan SLR dan menarik kesimpulan.")
'''
bab3a='''
H("3.1 Tahapan Penelitian",2)
P("Penelitian dilakukan dengan tahapan berikut:")
for q in ["Pengumpulan data stock ledger dan master artikel dari SAP, serta penilaian kelayakan data (subbab 3.2–3.3).","Penentuan metode sampling dan ukuran sampel untuk analisis inferensial (subbab 3.4).","Pembersihan data, deteksi anomali, dan pembentukan panel artikel × kampanye (subbab 3.5).","Statistik deskriptif dan EDA untuk menggambarkan data dan pola yang berkaitan dengan temuan SLR (subbab 4.2).","Uji hipotesis, regresi logistik, dan validasi temporal (subbab 3.6 dan 4.3).","Implementasi dan evaluasi framework hybrid LSTM–XGBoost–Bayesian-POMDP (subbab 3.7–3.8 dan 4.4).","Interpretasi, penilaian keselarasan dengan SLR, dan penyusunan kesimpulan serta saran (subbab 4.6 dan Bab V)."]: B(q)
'''
bab3b='''
H("3.5 Teknik Pembersihan Data dan Pembentukan Panel",2)
P("Pembersihan data dilakukan dengan prinsip menjaga lonjakan permintaan yang valid. Langkahnya: (i) memeriksa missing value, duplikat (artikel, tanggal), dan kolom konstan; (ii) merekonstruksi stok dari akumulasi arus ledger dan memvalidasinya dengan kuantitas pada master; (iii) menandai anomali dengan aturan bisnis (stok negatif, retur lebih besar daripada penjualan, reversal massal yaitu retur ≥ 90% penjualan dan ≥ 100 unit) serta Isolation Forest dengan contamination 0,5% dan seed 42; (iv) mempertahankan baris yang ditandai Isolation Forest tetapi jatuh pada hari lonjakan pasar (total penjualan harian > 1,5× median 29 hari sebelumnya); (v) melakukan winsorize penjualan anomali pada persentil ke-99 per artikel dan menolkan reversal massal; serta (vi) membandingkannya dengan aturan IQR per artikel sebagai pembanding.")
P("Panel dibentuk untuk tiap kampanye SO pada tanggal T: kandidat adalah artikel dengan stok sistem > 0 sebelum T. Fitur dihitung hanya dari data sebelum T (hari sejak jual terakhir, unit terjual 90 dan 365 hari, jumlah hari terjual, umur artikel, stok, harga, grup produk, dan riwayat kerugian pada SO sebelumnya). Label loss_event bernilai 1 bila koreksi bersih SO dan adjustment pada [T, T+14 hari] negatif; phantom bernilai 1 bila unit hilang ≥ stok sistem. Kelas ABC ditentukan pada tiap kampanye dengan ambang kumulatif 80% (A) dan 95% (B), berbasis volume penjualan 12 bulan untuk seluruh artikel dan berbasis nilai hanya untuk artikel berharga > 0.")
'''
bab3c='''
H("3.8 Metode Evaluasi Model",2)
P("Model prediktif dievaluasi dengan validasi temporal tanpa kebocoran: model dilatih pada kampanye 2–3 dan diuji pada kampanye 4. Metrik yang dilaporkan adalah AUC, recall event dan recall unit pada audit 20% artikel teratas, dengan interval kepercayaan AUC melalui bootstrap 2.000 ulangan dan uji selisih terhadap heuristik ABC. Pembanding yang dipakai adalah ranking acak, ABC volume 12 bulan, dan riwayat kerugian SO. Hasil framework hybrid dievaluasi dengan backtest pada kampanye 2–4 di mana parameter hanya dipelajari dari kampanye sebelumnya. Karena skor per artikel dari framework tidak tersedia, signifikansinya diuji secara aproksimatif (Hanley–McNeil untuk galat baku AUC dan interval Wilson untuk recall), dengan uji selisih tak berpasangan yang bersifat konservatif. Seluruh uji memakai α = 0,05 dua arah dengan koreksi Holm.")
'''
sist='''
H("1.6 Sistematika Penulisan",2)
P("Laporan disusun dalam lima bab. Bab I Pendahuluan memuat latar belakang, rumusan masalah, tujuan, manfaat, dan batasan masalah. Bab II Tinjauan Pustaka membahas konsep IRI, stock opname dan prioritisasi audit, deteksi anomali, peramalan permintaan, estimasi Bayes dan POMDP, metode evaluasi, serta temuan SLR yang diuji. Bab III Metodologi Penelitian menjelaskan data, sampling, teknik pembersihan, rancangan uji hipotesis, metodologi model hybrid, dan metode evaluasi. Bab IV Hasil dan Pembahasan menyajikan hasil pembersihan, statistik deskriptif dan inferensial, hasil framework IRI, dashboard, serta pembahasan keselarasan dengan SLR. Bab V Kesimpulan dan Saran merangkum jawaban atas pertanyaan penelitian dan rekomendasi. Daftar pustaka dan lampiran berada di bagian akhir.")
'''
pustaka='''
doc.add_page_break()
H("Daftar Pustaka")
P("Catatan: daftar berikut memuat rujukan konseptual yang dipakai pada Bab II dan III. Cocokkan dengan format sitasi (IEEE/APA) dosen, verifikasi detail terbitan, dan gabungkan dengan daftar referensi SLR milik Anda.",i=True)
for r in ["Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.","Cochran, W. G. (1977). Sampling Techniques (3rd ed.). New York: John Wiley & Sons.","DeHoratius, N., & Raman, A. (2008). Inventory record inaccuracy: An empirical analysis. Management Science, 54(4), 627–641.","DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. Biometrics, 44(3), 837–845.","Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology, 143(1), 29–36.","Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780.","Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.","Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998). Planning and acting in partially observable stochastic domains. Artificial Intelligence, 101(1–2), 99–134.","Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. Proceedings of the 8th IEEE International Conference on Data Mining, 413–422.","Raman, A., DeHoratius, N., & Ton, Z. (2001). Execution: The missing link in retail operations. California Management Review, 43(3), 136–152."]:
    p=doc.add_paragraph(r); p.paragraph_format.left_indent=Cm(1); p.paragraph_format.first_line_indent=Cm(-1)
'''
parts=[]
parts.append(H1("BAB I PENDAHULUAN"))
parts+= [seg("1.1 Latar belakang","1.1 Latar Belakang"),seg("1.2 Rumusan masalah","1.2 Rumusan Masalah"),seg("1.3 Tujuan","1.3 Tujuan Penelitian"),seg("1.4 Manfaat","1.4 Manfaat Penelitian"),seg("1.6 Cakupan dan batasan terhadap judul","1.5 Batasan Masalah"),sist]
parts.append(H1("BAB II TINJAUAN PUSTAKA")); parts.append(bab2)
parts.append(seg("1.5 Temuan SLR yang diuji","2.7 Temuan SLR yang Diuji dan Kerangka Pemikiran")); parts.append(kerangka)
parts.append(H1("BAB III METODOLOGI PENELITIAN")); parts+=[bab3a,seg("2.1 Sumber dan deskripsi data","3.2 Sumber dan Deskripsi Data"),seg("2.2 Argumentasi kelayakan data","3.3 Kelayakan Data"),seg("2.3 Metode sampling dan rumus","3.4 Metode Sampling dan Rumus"),bab3b,seg("4.1 Rancangan dan formulasi hipotesis","3.6 Rumusan Hipotesis dan Uji Statistik"),seg("5.1 Arsitektur dan metodologi model hybrid","3.7 Metodologi Model Hybrid"),bab3c]
parts.append(H1("BAB IV HASIL DAN PEMBAHASAN"))
parts.append(seg("3.2 Pembersihan data (cleaning)","4.1 Hasil Pembersihan Data"))
parts.append(sub("4.2 Hasil Statistik Deskriptif"))
parts+= [seg("3.1 Ringkasan data dan kaitannya dengan SLR","4.2.1 Ringkasan Data dan Kaitannya dengan SLR",3),seg("3.3 Statistik deskriptif numerik","4.2.2 Statistik Deskriptif Numerik",3),seg("3.4 Statistik deskriptif kategorik","4.2.3 Statistik Deskriptif Kategorik",3),seg("3.5 EDA: konsentrasi kerugian, hubungan antarvariabel","4.2.4 EDA: Konsentrasi Kerugian dan Hubungan Antarvariabel",3),seg("3.6 Kesimpulan deskriptif dan pertanyaan penelitian","4.2.5 Kesimpulan Deskriptif dan Pertanyaan Penelitian",3)]
parts.append(sub("4.3 Hasil Statistik Inferensial"))
parts+= [seg("4.2 Hasil uji hipotesis","4.3.1 Hasil Uji Hipotesis",3),seg("4.3 Regresi logistik multivariat","4.3.2 Regresi Logistik Multivariat",3),seg("4.4 Validasi temporal: model vs heuristik","4.3.3 Validasi Temporal: Model vs Heuristik",3)]
parts.append(seg("5. Hasil Implementasi Framework IRI (Multi-Stage Hybrid)","4.4 Hasil Implementasi Framework IRI (Multi-Stage Hybrid)",2))
parts+= [seg("5.2 Stage 1: screening anomali","4.4.1 Stage 1: Screening Anomali",3),seg("5.3 Stage 2: peramalan permintaan mingguan","4.4.2 Stage 2: Peramalan Permintaan Mingguan",3),seg("5.4 Stage 3: backtest audit prioritas","4.4.3 Stage 3: Backtest Audit Prioritas",3),seg("5.5 Uji signifikansi aproksimatif atas hasil backtest","4.4.4 Uji Signifikansi Aproksimatif atas Hasil Backtest",3),seg("5.6 Kalibrasi, parameter, dan daftar audit","4.4.5 Kalibrasi, Parameter, dan Daftar Audit",3)]
parts.append(seg("Dashboard insight bisnis","4.5 Dashboard Insight Bisnis",2))
parts.append(sub("4.6 Pembahasan"))
parts+= [seg("6.1 Insight bisnis dan teknis","4.6.1 Insight Bisnis dan Teknis",3),seg("6.3 Keselarasan dengan SLR","4.6.2 Keselarasan dengan SLR",3),seg("6.4 Justifikasi akhir","4.6.3 Justifikasi Akhir",3),seg("6.2 Keterbatasan","4.6.4 Keterbatasan",3)]
parts.append(H1("BAB V KESIMPULAN DAN SARAN"))
parts+= [seg("7.1 Kesimpulan","5.1 Kesimpulan"),seg("7.2 Saran","5.2 Saran")]
parts.append(pustaka)
body_code="\n".join(parts)
# ringkasan: ubah rujukan bab
cover2=cover.rstrip()
toc='''
H("Daftar Isi",2)
def _toc():
    p=doc.add_paragraph(); r=p.add_run()
    def fc(t):
        e=OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"),t); return e
    ins=OxmlElement("w:instrText"); ins.set(qn("xml:space"),"preserve"); ins.text=' TOC \\\\o "1-2" \\\\h \\\\z \\\\u '
    t=OxmlElement("w:t"); t.text="Daftar isi akan muncul setelah dokumen dibuka di Word: klik kanan di sini lalu pilih Update Field."
    r._r.append(fc("begin")); r._r.append(ins); r._r.append(fc("separate")); r._r.append(t); r._r.append(fc("end"))
    st=doc.settings.element; u=OxmlElement("w:updateFields"); u.set(qn("w:val"),"true"); st.append(u)
_toc()
doc.add_page_break()
'''
hooks='''
import re, json, os
MAPF="out/map_bab.json"; PASS1=os.environ.get("PASS")=="1"
MAP=None if PASS1 or not os.path.exists(MAPF) else json.load(open(MAPF))
SEQ={"Tabel":[],"Gambar":[]}
CHREF=[("rincian di Bab 6","rincian di Bab IV"),("Bab 3 (cleaning): Isolation Forest","Subbab 4.1 (cleaning): Isolation Forest"),("uji aproksimatif (Bab 5)","uji aproksimatif (subbab 4.4)"),("pada Tabel 1 dan Bab 6 karena","pada Tabel 1 dan subbab 4.6 karena"),("(Bab 5.4–5.5)","(subbab 4.4.3–4.4.4)"),("(Bab 5.1)","(subbab 3.7)"),("pada Bab 4 (K4)","pada subbab 4.3 (K4)"),("Pada Bab 4 (K4)","Pada subbab 4.3 (K4)"),("seperti pada Bab 4","seperti pada subbab 4.3"),("pada Bab 4.","pada subbab 4.3."),("pada Bab 3.","pada subbab 4.2."),("pada Bab 3,","pada subbab 4.2,"),("Bab 3–4","subbab 4.2–4.3"),("(Bab 3)","(subbab 4.1)"),("dashboard (Bab 6)","dashboard (subbab 4.5)"),("sumber Bab 5","sumber subbab 4.4"),("Insight di atas dirangkum","Insight bisnis (subbab 4.6.1) dirangkum")]
def fx(t):
    t=str(t)
    if MAP is None: return t
    t=re.sub(r"\\b(Tabel|Gambar) (\\d+)\\b",lambda m:f"{m.group(1)} {MAP[m.group(1)].get(m.group(2),m.group(2))}",t)
    for a,b in CHREF: t=t.replace(a,b)
    return t
def note(cap):
    m=re.match(r"(Tabel|Gambar) (\\d+)\\.",cap or "")
    if m: SEQ[m.group(1)].append(m.group(2))
'''
pre=prelude
pre=pre.replace("doc=Document()",hooks+"\ndoc=Document()",1)
pre=pre.replace("r=p.add_run(t); r.bold=b; r.italic=i","r=p.add_run(fx(t)); r.bold=b; r.italic=i",1)
pre=pre.replace("for t,b in parts: r=p.add_run(t); r.bold=b","for t,b in parts: r=p.add_run(fx(t)); r.bold=b",1)
pre=pre.replace('    if "**" in t:','    t=fx(t)\n    if "**" in t:',1)
pre=pre.replace("r=p.add_run(str(v)); r.font.size=Pt(fs)","r=p.add_run(fx(v)); r.font.size=Pt(fs)",1)
pre=pre.replace("    if cap: c=P(cap,b=True)","    note(cap)\n    if cap: c=P(cap,b=True)",1)
pre=pre.replace('    doc.add_picture(f"{FG}/{f}"','    note(cap)\n    doc.add_picture(f"{FG}/{f}"',1)
assert "note(cap)" in pre and "fx(t)" in pre and "fx(v)" in pre
# ringkasan: perbaiki rujukan lewat CHREF (runtime). cover tetap.
tail='''
if PASS1:
    mp={k:{o:str(i+1) for i,o in enumerate(v)} for k,v in SEQ.items()}
    json.dump(mp,open(MAPF,"w")); print("map",{k:len(v) for k,v in mp.items()})
doc.save(os.environ.get("OUTDOC","Laporan_Format_Bab_I-V.docx")); print("ok")
'''
lamp2=lamp.replace('doc.save("Laporan_Tugas_Besar_Statistics_for_CS.docx"); print("ok")','')
final=pre+"\n"+cover2+"\n"+toc+"\n"+ring+"\n"+body_code+"\n"+lamp2+"\n"+tail
open("04b_laporan_bab_I-V.py","w",encoding="utf-8").write(final); print("generated",len(final))
