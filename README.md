# Prediksi IRI dan Prioritas Stock Opname pada Ritel (Statistik Deskriptif dan Inferensial)

Kode analisis untuk Tugas Besar Pra-UAS *Statistics for Computer Science*:
**Model Hybrid LSTM, XGBoost, dan Bayesian-POMDP untuk Prediksi Inventory Record Inaccuracy (IRI) dan Prioritas Stock Opname pada Ritel Store**.

Repositori ini berisi kode saja. **Data mentah perusahaan tidak disertakan.**

## Isi
| File | Fungsi |
|---|---|
| `01_prepare.py` | cleaning, deteksi anomali (Isolation Forest + aturan bisnis + pembanding IQR), panel artikel × kampanye SO |
| `02_eda.py` | statistik deskriptif dan gambar EDA |
| `03_inferensial.py` | sampling (Cochran + FPC), uji hipotesis (chi-square, Mann-Whitney, Kruskal-Wallis, Holm), regresi logistik, validasi temporal |
| `06_framework_fig.py`, `07_framework_uji.py`, `fw_util.py` | gambar dan uji signifikansi aproksimatif atas hasil framework IRI |
| `04_laporan.py` | menyusun laporan Word (format Bab 1–7) |
| `gen_bab.py` | membuat `04b_laporan_bab_I-V.py` (laporan format Bab I–V) dari `04_laporan.py` |
| `05_dashboard.py`, `dash_template.html` | membuat dashboard HTML interaktif |
| `notebook_colab.ipynb` | seluruh alur di Google Colab |

## Cara menjalankan (lokal)
```bash
pip install -r requirements.txt
export HASIL_PATH=data/HASIL_FRAMEWORK_IRI.xlsx      # Windows: set HASIL_PATH=...
python 01_prepare.py data/ANON_ALL_DATA_HASIL_ANALISIS.xlsx
python 02_eda.py
python 03_inferensial.py
python 06_framework_fig.py
python 07_framework_uji.py
python 04_laporan.py
python 05_dashboard.py data/HASIL_FRAMEWORK_IRI.xlsx
```
Laporan format Bab I–V: `python gen_bab.py`, lalu `PASS=1 OUTDOC=tmp.docx python 04b_laporan_bab_I-V.py` dan `python 04b_laporan_bab_I-V.py`.

## Google Colab
Buka `notebook_colab.ipynb` di Colab (File → Open notebook → GitHub), jalankan semua sel, lalu unggah dua file Excel saat diminta.

## Data
Data berupa stock ledger SAP satu brand ritel (anonim) periode 12 Des 2023 – 17 Nov 2026 dan hasil implementasi framework IRI. File data tidak diunggah ke repositori ini. Seluruh hasil olahan bersifat turunan dari data tersebut dan dikecualikan lewat `.gitignore`.

## Catatan
Seed acak 42. Hasil bersifat asosiatif, bukan kausal. Lihat bab keterbatasan pada laporan.
