"""Dashboard Streamlit: Seleksi Fitur dengan GA dan SA pada SVM-RBF (Sonar & HCC Survival).

Jalankan lokal:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ga_sa_svm as core

ROOT = Path(__file__).parent
HASIL, DATA = ROOT / "hasil", ROOT / "data"

# nama metode di file hasil -> nama tampilan
METODE = ["M1 Random search", "M2 GA-SVM", "M3 SA-SVM"]
NAMA = {"M1 Random search": "SVM", "M2 GA-SVM": "GA-SVM", "M3 SA-SVM": "SA-SVM"}
WARNA = {"M1 Random search": "#8d99ae", "M2 GA-SVM": "#e76f51", "M3 SA-SVM": "#2a9d8f"}
IKON = {"M1 Random search": "📐", "M2 GA-SVM": "🧬", "M3 SA-SVM": "🔥"}

st.set_page_config(page_title="GA & SA untuk Seleksi Fitur SVM", page_icon="🧬", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #264653 0%, #2a9d8f 55%, #e9c46a 100%); color: #fff;
       padding: 24px 30px; border-radius: 18px; margin-bottom: 18px;}
.hero h1 {color: #fff; font-size: 1.85rem; margin: 0 0 4px 0;}
.hero p {margin: 0; opacity: .92;}
.kartu {background: #fff; border-radius: 16px; padding: 16px 18px 12px 18px; box-shadow: 0 3px 14px rgba(0,0,0,.07);
        border-top: 6px solid var(--w); height: 100%;}
.kartu h3 {margin: 0 0 10px 0; font-size: 1.15rem; color: #264653;}
.kartu .baris {display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px dashed #e5e7eb;}
.kartu .baris:last-child {border-bottom: none;}
.kartu .nilai {font-weight: 700; color: #1f2933;}
.kartu .sub {color: #6b7280; font-size: .8rem;}
.besar {font-size: 2rem; font-weight: 800; color: var(--w); line-height: 1.1;}
.chip {display:inline-block; padding: 2px 9px; border-radius: 999px; background: #eef2f6; color: #264653;
       font-size: .8rem; margin: 2px 3px;}
.judul-metode {padding: 12px 18px; border-radius: 12px; color: #fff; background: var(--w); margin: 6px 0 12px 0;}
.judul-metode h2 {color: #fff; margin: 0; font-size: 1.45rem;}
.judul-metode p {margin: 2px 0 0 0; opacity: .92;}
.bitbox {font-family: ui-monospace, Menlo, monospace; line-height: 1.9; word-break: break-all;}
.b {display:inline-block; width: 15px; text-align:center; margin: 1px; border-radius: 3px; font-size: 12px;}
.bf1 {background:#264653; color:#fff;} .bf0 {background:#d9e2e8; color:#264653;}
.bc {background:#f4a261; color:#1f2933;} .bg {background:#e9c46a; color:#1f2933;}
.bx {outline: 2px solid #7b2cbf;} .bm {background:#d62828 !important; color:#fff !important;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data dan hasil
@st.cache_data
def muat_hasil():
    return dict(uji=pd.read_csv(HASIL / "hasil_uji_per_seed.csv"), cv=pd.read_csv(HASIL / "hasil_cv_per_seed.csv"),
                tuning=pd.read_csv(HASIL / "tuning_parameter.csv"), konv=pd.read_csv(HASIL / "konvergensi.csv"),
                akhir=pd.read_csv(HASIL / "model_akhir_cv_terbaik.csv"))


@st.cache_resource
def muat_data(nama):
    return core.load_dataset(nama, DATA)


@st.cache_data(show_spinner="Menghitung ilustrasi…")
def cache_ilustrasi(nama, jenis, **kw):
    d = muat_data(nama)
    return {"rs": core.ilustrasi_rs, "ga": core.ilustrasi_ga, "sa": core.ilustrasi_sa}[jenis](d, **kw)


H = muat_hasil()


def hp_terbaik(ds):
    t = H["tuning"][(H["tuning"].dataset == ds) & H["tuning"].terpilih]
    return {m: dict(zip(g.parameter, g.value)) for m, g in t.groupby("method")}


def kandidat(meth, p):
    return sorted(H["tuning"][(H["tuning"].method == meth) & (H["tuning"].parameter == p)].value.unique())


def kartu(judul, warna, baris):
    isi = "".join(f"<div class='baris'><span>{k}</span><span class='nilai'>{v}</span></div>" for k, v in baris)
    return f"<div class='kartu' style='--w:{warna}'><h3>{judul}</h3>{isi}</div>"


def judul_metode(teks, sub, warna):
    st.markdown(f"<div class='judul-metode' style='--w:{warna}'><h2>{teks}</h2><p>{sub}</p></div>",
                unsafe_allow_html=True)


def koma(x, f="{:.3f}"):
    """Angka dengan koma desimal untuk LaTeX."""
    return f.format(x).replace(".", "{,}")


def fig_cm(r, d, warna):
    """Confusion matrix sebagai heatmap: jumlah, label TP/FN/FP/TN, dan persen per baris aktual."""
    z = np.array([[r["TP"], r["FN"]], [r["FP"], r["TN"]]], float)
    pct = z / z.sum(1, keepdims=True)
    lab = [["TP", "FN"], ["FP", "TN"]]
    teks = [[f"<b>{int(z[i, j])}</b><br>{lab[i][j]} · {pct[i, j]:.0%}" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=pct, x=[f"Prediksi {d['pos']}", f"Prediksi {d['neg']}"],
                               y=[f"Aktual {d['pos']}", f"Aktual {d['neg']}"], text=teks, texttemplate="%{text}",
                               textfont=dict(size=17), colorscale=[[0, "#f8fafc"], [1, warna]], zmin=0, zmax=1,
                               showscale=False, hovertemplate="%{y} · %{x}<extra></extra>", xgap=4, ygap=4))
    fig.update_layout(height=290, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"),
                      plot_bgcolor="#fff", paper_bgcolor="#fff")
    return fig


def bits_html(ch, n, swap=None, flips=()):
    out = []
    for p, v in enumerate(ch):
        cls = ("bf1" if v else "bf0") if p < n else ("bc" if p < n + core.NBITS else "bg")
        if swap and swap[0] <= p < swap[1]:
            cls += " bx"
        if p in flips:
            cls += " bm"
        out.append(f"<span class='b {cls}'>{int(v)}</span>")
    return "<div class='bitbox'>" + "".join(out) + "</div>"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🧬 GA & SA · SVM-RBF")
    ds = st.selectbox("Dataset", ["Sonar", "HCC"],
                      format_func=lambda x: {"Sonar": "🔊 Sonar (208 × 60)", "HCC": "🏥 HCC Survival (165 × 49)"}[x])
    halaman = st.radio("Halaman", ["🏠 Ringkasan", "📈 Konvergensi", "⚙️ Hyperparameter", "🔍 Confusion matrix",
                                   "▶️ Coba sendiri", "📚 Tentang metode"])
    st.divider()
    st.caption({"Sonar": "Sinyal sonar 60 pita frekuensi. Positif = **Mine** (111/208). Latih 166 · uji 42.",
                "HCC": "Data klinis 165 pasien kanker hati, ±10% nilai hilang. Positif = **meninggal ≤ 1 tahun** "
                       "(63/165). Latih 132 · uji 33."}[ds])

D = muat_data(ds)
uji = H["uji"][H["uji"].dataset == ds]
cvr = H["cv"][H["cv"].dataset == ds]
HP = hp_terbaik(ds)

st.markdown(f"<div class='hero'><h1>Seleksi Fitur dengan GA dan SA pada SVM-RBF</h1>"
            f"<p>Dataset <b>{ds}</b> · SVM vs GA-SVM vs SA-SVM</p></div>", unsafe_allow_html=True)

# ================================================================ RINGKASAN
if halaman == "🏠 Ringkasan":
    agg = uji.groupby("metode").agg(F_cv=("F_cv", "mean"), F_cv_sd=("F_cv", "std"), k=("n_fitur", "mean"),
                                    red=("reduksi_pct", "mean"), acc=("akurasi", "mean"), acc_sd=("akurasi", "std"),
                                    f1=("F1", "mean"), rec=("recall", "mean"), t=("waktu_s", "mean")).reindex(METODE)
    cols = st.columns(3)
    for c, m in zip(cols, METODE):
        r = agg.loc[m]
        c.markdown(kartu(f"{IKON[m]} {NAMA[m]}", WARNA[m], [
            ("Akurasi CV (latih)", f"{r.F_cv:.3f} <span class='sub'>± {r.F_cv_sd:.3f}</span>"),
            ("Akurasi uji", f"{r.acc:.3f} <span class='sub'>± {r.acc_sd:.3f}</span>"),
            ("F1 uji", f"{r.f1:.3f}"), ("Recall uji", f"{r.rec:.3f}"),
            ("Jumlah fitur", f"{r.k:.1f} / {D['n_feat']} <span class='sub'>(−{r.red:.0f}%)</span>"),
            ("Waktu per run", f"{r.t:.1f} s")]), unsafe_allow_html=True)
    st.caption("Rata-rata ± sd dari 5 seed.")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Akurasi rata-rata 5 seed**")
        fig = go.Figure()
        for nama, kol, pola in [("Akurasi CV (latih)", "F_cv", ""), ("Akurasi uji", "acc", "/")]:
            fig.add_bar(name=nama, x=[NAMA[m] for m in METODE], y=agg[kol],
                        marker=dict(color=[WARNA[m] for m in METODE], pattern_shape=pola,
                                    opacity=1 if pola == "" else .55),
                        text=[f"{v:.3f}" for v in agg[kol]], textposition="outside")
        fig.update_layout(barmode="group", height=360, margin=dict(t=30, b=10, l=10, r=10),
                          yaxis=dict(range=[min(.5, agg[["F_cv", "acc"]].min().min() - .1), 1], title="Akurasi"),
                          legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Jumlah fitur terpilih (rata-rata 5 seed)**")
        fig = go.Figure(go.Bar(x=agg.k, y=[NAMA[m] for m in METODE], orientation="h",
                               marker_color=[WARNA[m] for m in METODE],
                               text=[f"{v:.1f}" for v in agg.k], textposition="inside"))
        fig.update_layout(height=360, margin=dict(t=30, b=10, l=10, r=10), xaxis=dict(title="Fitur",
                          range=[0, D["n_feat"] * 1.05]), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")

# ================================================================ KONVERGENSI
elif halaman == "📈 Konvergensi":
    k = H["konv"][H["konv"].dataset == ds]
    P = {m: k[k.metode == m].pivot(index="seed", columns="evaluasi", values="F_terbaik") for m in METODE}
    st.markdown("**Akurasi CV terbaik sejauh ini** — garis = rata-rata 5 seed, pita = rentang min–maks 5 seed")
    fig = go.Figure()
    for m in METODE:
        A = P[m].to_numpy()
        x = np.arange(1, A.shape[1] + 1)
        mu, lo, hi = A.mean(0), A.min(0), A.max(0)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor=WARNA[m],
                                 opacity=.18, line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=mu, name=NAMA[m], line=dict(color=WARNA[m], width=3.5),
                                 hovertemplate=f"{NAMA[m]}: %{{y:.4f}}<extra></extra>"))
        fig.add_annotation(x=200, y=mu[-1], text=f"<b>{mu[-1]:.3f}</b>", showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=WARNA[m], size=13))
    fig.update_layout(height=470, hovermode="x unified", margin=dict(t=40, b=60, l=10, r=10),
                      xaxis=dict(title=dict(text="Jumlah evaluasi fitness", standoff=12), range=[0, 218]),
                      yaxis_title="Akurasi CV terbaik sejauh ini",
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0))
    st.plotly_chart(fig, width="stretch")

    tbl = pd.DataFrame({e: [P[m].to_numpy()[:, e - 1].mean() for m in METODE] for e in [25, 50, 100, 200]},
                       index=[NAMA[m] for m in METODE])
    tbl.columns = [f"Evaluasi ke-{e}" for e in tbl.columns]
    tbl.index.name = "Akurasi CV terbaik (rata-rata 5 seed)"
    st.dataframe(tbl.style.format("{:.3f}"), width="stretch")

# ================================================================ HYPERPARAMETER
elif halaman == "⚙️ Hyperparameter":
    st.caption("Parameter yang diuji, nilai terbaiknya, dan akurasi CV (rata-rata ± sd 5 seed) dengan parameter "
               f"terbaik itu pada {ds}.")
    cvagg = cvr.groupby("metode").F_cv.agg(["mean", "std"])
    akhir = H["akhir"][H["akhir"].dataset == ds].set_index("metode")
    best_svm = cvr[(cvr.metode == METODE[0]) & (cvr.seed == akhir.loc[METODE[0], "seed"])].iloc[0]
    nama_p = {"Pc": "Pc (peluang crossover)", "Pm": "Pm (peluang mutasi per bit)", "T0": "T₀ (suhu awal)",
              "alpha": "α (laju pendinginan)", "step": "Langkah log₁₀C / log₁₀γ"}
    isi = {
        METODE[0]: [("C", "200 nilai acak log-uniform di [0,01 ; 128]", f"{best_svm.C:.4g}"),
                    ("γ", "200 nilai acak log-uniform di [0,001 ; 5]", f"{best_svm.gamma:.4g}")],
        METODE[1]: [(nama_p[p], " · ".join(f"{v:g}" for v in kandidat("GA", p)), f"{HP['GA'][p]:g}") for p in ["Pc", "Pm"]],
        METODE[2]: [(nama_p[p], " · ".join(f"{v:g}" for v in kandidat("SA", p)), f"{HP['SA'][p]:g}")
                    for p in ["T0", "alpha", "step"]],
    }
    for i, m in enumerate(METODE):
        if i:
            st.divider()
        judul_metode(f"{IKON[m]} {NAMA[m]}", "", WARNA[m])
        a, b = st.columns([3, 1])
        a.dataframe(pd.DataFrame(isi[m], columns=["Parameter", "Nilai yang diuji", "Terbaik"]),
                    hide_index=True, width="stretch")
        b.markdown(f"<div class='kartu' style='--w:{WARNA[m]}'><div class='sub'>Akurasi CV dengan parameter terbaik"
                   f"</div><div class='besar'>{cvagg.loc[m, 'mean']:.3f}</div><div class='sub'>± "
                   f"{cvagg.loc[m, 'std']:.3f} (5 seed)</div></div>", unsafe_allow_html=True)
        if m == METODE[0]:
            st.caption("C dan γ terbaik diambil dari run SVM dengan akurasi CV tertinggi.")

# ================================================================ CONFUSION MATRIX
elif halaman == "🔍 Confusion matrix":
    st.caption("Confusion matrix data uji dari model akhir tiap metode (run dengan akurasi CV tertinggi).")
    akhir = H["akhir"][H["akhir"].dataset == ds].set_index("metode")
    cols = st.columns(3)
    for c, m in zip(cols, METODE):
        r = akhir.loc[m]
        with c:
            st.markdown(f"<div class='judul-metode' style='--w:{WARNA[m]}'><h2>{IKON[m]} {NAMA[m]}</h2>"
                        f"<p>seed {int(r.seed)} · {int(r.n_fitur)} fitur</p></div>", unsafe_allow_html=True)
            st.plotly_chart(fig_cm(r, D, WARNA[m]), width="stretch")
            st.markdown(f"<span class='chip'>akurasi {r.akurasi:.3f}</span><span class='chip'>precision "
                        f"{r.precision:.3f}</span><span class='chip'>recall {r.recall:.3f}</span>"
                        f"<span class='chip'>F1 {r.F1:.3f}</span>", unsafe_allow_html=True)

# ================================================================ COBA SENDIRI
elif halaman == "▶️ Coba sendiri":
    st.caption("Jalankan satu run dengan parameter pilihan Anda (200 evaluasi ≈ 5–20 detik). "
               "Nilai awal = hyperparameter terbaik untuk dataset ini.")
    c1, c2, c3 = st.columns(3)
    metode = c1.selectbox("Metode", METODE, index=1, format_func=lambda m: NAMA[m])
    seed = c2.number_input("Seed", 0, 9999, 0)
    budget = c3.slider("Anggaran evaluasi", 50, 200, 200, step=10)
    params = {}
    if metode == "M2 GA-SVM":
        a, b, c = st.columns(3)
        params["Pc"] = a.select_slider("Pc", [0.6, 0.7, 0.8, 0.9, 0.95], HP["GA"]["Pc"])
        params["Pm"] = b.select_slider("Pm", [0.001, 0.005, 0.01, 0.02, 0.05], HP["GA"]["Pm"])
        params["pop_size"] = c.select_slider("Populasi", [10, 20, 30, 40], 20)
    elif metode == "M3 SA-SVM":
        a, b, c = st.columns(3)
        params["T0"] = a.select_slider("T₀", [0.005, 0.01, 0.05, 0.1, 0.2], HP["SA"]["T0"])
        params["alpha"] = b.select_slider("α", [0.80, 0.85, 0.90, 0.95, 0.99], HP["SA"]["alpha"])
        params["step"] = c.select_slider("Langkah", [0.1, 0.25, 0.5, 1.0], HP["SA"]["step"])

    if st.button("🚀 Jalankan", type="primary"):
        bar = st.progress(0.0, text="Mulai…")

        def cb(i, total, best):
            bar.progress(i / total, text=f"Evaluasi {i}/{total} · akurasi CV terbaik {best:.4f}")

        fn = {"M1 Random search": core.run_rs, "M2 GA-SVM": core.run_ga, "M3 SA-SVM": core.run_sa}[metode]
        hasil = fn(D, int(seed), budget=budget, callback=cb, **params)
        ev = core.evaluate_test(D, hasil["best"])
        b_ = hasil["best"]
        bar.empty()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Akurasi CV", f"{b_['F']:.4f}")
        m2.metric("Akurasi uji", f"{ev['akurasi']:.3f}")
        m3.metric("F1 uji", f"{ev['F1']:.3f}")
        m4.metric("Jumlah fitur", f"{b_['k']} / {D['n_feat']}")
        a, b = st.columns([3, 2])
        with a:
            st.markdown("**Akurasi CV terbaik sejauh ini**")
            fig = go.Figure(go.Scatter(x=np.arange(1, len(hasil["hist"]) + 1), y=hasil["hist"], mode="lines",
                                       line=dict(color=WARNA[metode], width=3)))
            fig.update_layout(height=300, margin=dict(t=10, b=50, l=10, r=10), xaxis_title="Jumlah evaluasi fitness",
                              yaxis=dict(range=[min(hasil["hist"]) - .02, max(hasil["hist"]) + .02]))
            st.plotly_chart(fig, width="stretch")
        with b:
            st.markdown("**Confusion matrix data uji**")
            st.plotly_chart(fig_cm(ev, D, WARNA[metode]), width="stretch")
        st.markdown(f"C = **{10 ** b_['logC']:.4g}**, γ = **{10 ** b_['logG']:.4g}**")
        if metode != "M1 Random search":
            st.markdown("".join(f"<span class='chip'>{f}</span>" for f in np.array(D["names"])[b_["mask"]]),
                        unsafe_allow_html=True)

# ================================================================ TENTANG METODE
else:
    st.subheader("Alur penelitian")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#264653",
          fillcolor="#eef6f5"];
  data [label="Data UCI\\nSonar / HCC"]; split [label="Split stratified 80:20\\n+ 5-fold CV di data latih"];
  rs [label="SVM\\nsemua fitur", fillcolor="#e5e7eb"];
  ga [label="GA-SVM\\nfitur + (C, γ)", fillcolor="#fbd5c8"];
  sa [label="SA-SVM\\nfitur + (C, γ)", fillcolor="#cdeae6"];
  fit [label="Fitness = rata-rata\\nakurasi 5-fold CV\\n(200 evaluasi)"];
  akhir [label="Latih ulang solusi terbaik\\nuji sekali di data uji"];
  data -> split; split -> rs; split -> ga; split -> sa; rs -> fit; ga -> fit; sa -> fit; fit -> akhir; }
""")
    st.markdown("**Fungsi objektif** (dimaksimalkan; bila dua kandidat berselisih kurang dari 0,001, dipilih yang "
                "fiturnya lebih sedikit):")
    st.latex(r"\max_{S,\,C,\,\gamma}\; F(S,C,\gamma)=\frac{1}{5}\sum_{k=1}^{5}\mathrm{Akurasi}_k(S,C,\gamma)")

    # ------------------------------------------------------------ SVM
    st.divider()
    judul_metode("📐 SVM (pembanding)", "Semua fitur dipakai; C dan γ dicari dengan random search (200 sampel).",
                 WARNA[METODE[0]])
    with st.container(border=True):
        st.markdown("Setiap sampel mengambil dua bilangan acak, lalu memetakannya ke skala log:")
        st.latex(r"u_1,u_2\sim\mathcal{U}(0,1),\qquad \log_{10}C=-2+4{,}107\,u_1,\qquad "
                 r"\log_{10}\gamma=-3+3{,}699\,u_2")
        seed_rs = st.number_input("Seed ilustrasi", 0, 999, 0, key="seed_rs")
        rs = pd.DataFrame(cache_ilustrasi(ds, "rs", seed=int(seed_rs)))
        st.dataframe(rs.rename(columns={"sampel": "Sampel", "log10C": "log₁₀C", "log10g": "log₁₀γ", "gamma": "γ",
                                        "F": "Akurasi CV"})
                     .style.format({"log₁₀C": "{:.3f}", "C": "{:.4g}", "log₁₀γ": "{:.3f}", "γ": "{:.4g}",
                                    "Akurasi CV": "{:.4f}"}), hide_index=True, width="stretch")
        st.caption("Empat sampel pertama. Diulang 200 kali; pasangan (C, γ) dengan akurasi CV tertinggi dipilih.")

    # ------------------------------------------------------------ GA
    st.divider()
    judul_metode("🧬 GA-SVM", "Populasi 20 · seleksi roulette · crossover dua titik · mutasi bit · elitism 1 individu",
                 WARNA[METODE[1]])
    with st.container(border=True):
        st.markdown("**Coba ubah parameter** (nilai awal = terbaik untuk dataset ini)")
        a, b, c = st.columns(3)
        Pc = a.select_slider("Pc", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0], float(HP["GA"]["Pc"]), key="ga_pc")
        Pm = b.select_slider("Pm", [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1], float(HP["GA"]["Pm"]), key="ga_pm")
        seed_ga = c.number_input("Seed ilustrasi", 0, 999, 0, key="seed_ga")
    g = cache_ilustrasi(ds, "ga", seed=int(seed_ga), Pc=float(Pc), Pm=float(Pm))
    n, p0 = g["n"], g["pop"][0]
    with st.container(border=True):
        st.markdown("##### 1 · Kromosom dan dekode")
        st.markdown(f"{n} bit fitur (<span class='b bf1'>1</span> dipakai, <span class='b bf0'>0</span> tidak) · "
                    f"12 bit C <span class='b bc'>·</span> · 12 bit γ <span class='b bg'>·</span> — contoh individu 1:",
                    unsafe_allow_html=True)
        st.markdown(bits_html(p0["chrom"], n), unsafe_allow_html=True)
        st.latex(rf"v_C={g['vC']}\;\Rightarrow\;\log_{{10}}C=-2+\frac{{{g['vC']}}}{{4095}}\times4{{,}}107="
                 rf"{koma(p0['logC'])}\;\Rightarrow\;C={koma(10 ** p0['logC'], '{:.4g}')}")
        st.latex(rf"v_\gamma={g['vG']}\;\Rightarrow\;\log_{{10}}\gamma=-3+\frac{{{g['vG']}}}{{4095}}\times3{{,}}699="
                 rf"{koma(p0['logG'])}\;\Rightarrow\;\gamma={koma(10 ** p0['logG'], '{:.4g}')}")
        st.markdown(f"Bit fitur bernilai 1: **{p0['k']} fitur** dipakai.")
    with st.container(border=True):
        st.markdown("##### 2 · Fitness")
        st.latex(r"F=\frac{" + "+".join(koma(v) for v in p0["folds"]) + r"}{5}=" + koma(np.mean(p0["folds"]), "{:.4f}"))
    with st.container(border=True):
        st.markdown("##### 3 · Seleksi roulette")
        st.latex(r"p_i=\frac{F_i}{\sum_{j}F_j}\qquad\text{induk} = \text{individu pertama dengan }\sum_{j\le i}p_j\ge r,"
                 r"\; r\sim\mathcal{U}(0,1)")
        st.caption("Populasi diperkecil menjadi 6 individu agar mudah dilihat (run sebenarnya 20).")
        pop = pd.DataFrame({"Individu": range(1, 7), "Fitur": [p["k"] for p in g["pop"]],
                            "F": [p["F"] for p in g["pop"]], "pᵢ": g["prob"], "Kumulatif": g["cum"]})
        a, b = st.columns([3, 2])
        a.dataframe(pop.style.format({"F": "{:.4f}", "pᵢ": "{:.3f}", "Kumulatif": "{:.3f}"}), hide_index=True,
                    width="stretch")
        fig = go.Figure(go.Pie(labels=[f"Ind. {i}" for i in range(1, 7)], values=g["prob"], hole=.45, sort=False,
                               direction="clockwise", textinfo="label+percent",
                               marker=dict(colors=["#264653", "#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51"])))
        fig.update_layout(height=240, margin=dict(t=5, b=5, l=5, r=5), showlegend=False)
        b.plotly_chart(fig, width="stretch")
        st.latex(rf"r_1={koma(g['r'][0])}\Rightarrow\text{{induk A = individu {g['a'] + 1}}},\qquad "
                 rf"r_2={koma(g['r'][1])}\Rightarrow\text{{induk B = individu {g['b'] + 1}}}")
    with st.container(border=True):
        i, j = g["cut"]
        st.markdown("##### 4 · Crossover dua titik")
        tanda = "<" if g["crossed"] else r"\ge"
        status = "dilakukan" if g["crossed"] else "tidak dilakukan"
        st.latex(rf"u={koma(g['u_c'])}\;{tanda}\;P_c={koma(g['Pc'], '{:g}')}"
                 rf"\;\Rightarrow\;\text{{crossover {status}}}")
        st.markdown(f"Titik potong bit {i} dan {j}; segmen bergaris ungu ditukar.")
        st.markdown("Induk A")
        st.markdown(bits_html(g["pop"][g["a"]]["chrom"], n, swap=(i, j)), unsafe_allow_html=True)
        st.markdown("Induk B")
        st.markdown(bits_html(g["pop"][g["b"]]["chrom"], n, swap=(i, j)), unsafe_allow_html=True)
        st.markdown("Anak 1 sebelum mutasi")
        st.markdown(bits_html(g["before_mut"][0], n, swap=(i, j) if g["crossed"] else None), unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("##### 5 · Mutasi bit")
        st.latex(rf"P(\text{{bit dibalik}})=P_m={koma(g['Pm'], '{:g}')}\quad\Rightarrow\quad"
                 rf"\text{{rata-rata }}{koma(g['Pm'] * g['L'], '{:.2f}')}\text{{ bit per anak}}")
        for q in range(2):
            fl_ = g["flips"][q]
            st.markdown(f"Anak {q + 1}: {len(fl_)} bit berubah (merah)")
            st.markdown(bits_html(g["kids"][q]["chrom"], n, flips=set(fl_)), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({"Anak": [1, 2], "Fitur": [k_["k"] for k_ in g["kids"]],
                                   "C": [10 ** k_["logC"] for k_ in g["kids"]], "γ": [10 ** k_["logG"] for k_ in g["kids"]],
                                   "F": [k_["F"] for k_ in g["kids"]]})
                     .style.format({"C": "{:.3g}", "γ": "{:.3g}", "F": "{:.4f}"}), hide_index=True)
    with st.container(border=True):
        st.markdown("##### 6 · Elitism")
        e = g["pop"][g["elite"]]
        st.markdown(f"Individu terbaik, **individu {g['elite'] + 1}** (F = {e['F']:.4f}, {e['k']} fitur), disalin utuh "
                    f"ke generasi berikutnya; sisanya diisi anak hasil langkah 3–5. Diulang sampai 200 evaluasi.")

    # ------------------------------------------------------------ SA
    st.divider()
    judul_metode("🔥 SA-SVM", "Multi-start 10 titik · 5 kandidat per suhu · kriteria Metropolis · pendinginan geometrik · "
                              "restart setelah 8 tingkat tanpa perbaikan", WARNA[METODE[2]])
    with st.container(border=True):
        st.markdown("**Coba ubah parameter** (nilai awal = terbaik untuk dataset ini)")
        a, b, c, d_ = st.columns(4)
        T0 = a.select_slider("T₀", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], float(HP["SA"]["T0"]), key="sa_t0")
        alpha = b.select_slider("α", [0.80, 0.85, 0.90, 0.95, 0.99], float(HP["SA"]["alpha"]), key="sa_a")
        step = c.select_slider("Langkah", [0.1, 0.25, 0.5, 1.0], float(HP["SA"]["step"]), key="sa_s")
        seed_sa = d_.number_input("Seed ilustrasi", 0, 999, 0, key="seed_sa")
    s_ = cache_ilustrasi(ds, "sa", seed=int(seed_sa), T0=float(T0), alpha=float(alpha), step=float(step))
    with st.container(border=True):
        st.markdown("##### 1 · Multi-start: 10 titik acak, mulai dari yang terbaik")
        F0 = [x["F"] for x in s_["starts"]]
        fig = go.Figure(go.Bar(x=[str(q) for q in range(1, 11)], y=F0,
                               marker_color=[WARNA[METODE[2]] if q == s_["best_start"] else "#cbd5e1"
                                             for q in range(10)], text=[f"{v:.3f}" for v in F0],
                               textposition="outside"))
        fig.update_layout(height=250, margin=dict(t=10, b=40, l=10, r=10), xaxis_title="Titik awal",
                          yaxis=dict(title="Akurasi CV", range=[max(0, min(F0) - .1), 1]))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Titik {s_['best_start'] + 1} (berwarna) menjadi solusi awal.")
    with st.container(border=True):
        st.markdown("##### 2 · Tetangga dan kriteria Metropolis")
        st.markdown("Tetangga: 50% balik 1 bit fitur, 25% geser log₁₀C, 25% geser log₁₀γ sebesar ± langkah.")
        st.latex(r"\Delta F=F_\text{baru}-F_\text{lama},\qquad P(\text{terima})=\min\left\{1,\;e^{\Delta F/T}\right\}"
                 r",\qquad\text{diterima bila } u<P,\; u\sim\mathcal{U}(0,1)")
        stp = pd.DataFrame(s_["steps"])
        st.dataframe(pd.DataFrame({"Langkah": stp.langkah, "T": stp["T"], "Gerakan": stp.gerak, "F lama": stp.F_lama,
                                   "F baru": stp.F_baru, "ΔF": stp.dF, "P": stp.P,
                                   "u": ["–" if pd.isna(v) else f"{v:.3f}" for v in stp.u],
                                   "Keputusan": np.where(stp.diterima, "✅ diterima", "❌ ditolak")})
                     .style.format({"T": "{:.4g}", "F lama": "{:.4f}", "F baru": "{:.4f}", "ΔF": "{:+.4f}",
                                    "P": "{:.3f}"}), hide_index=True, width="stretch")
        st.caption("10 langkah pertama. Bila ΔF ≥ 0 langsung diterima tanpa bilangan acak u.")
    with st.container(border=True):
        st.markdown("##### 3 · Pendinginan dan restart")
        st.latex(rf"T_\ell=T_0\,\alpha^\ell={koma(T0, '{:g}')}\times{koma(alpha, '{:g}')}^\ell"
                 r"\qquad(\text{5 kandidat per tingkat }\ell)")
        lv = np.arange(0, 40)
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Scatter(x=lv, y=T0 * alpha ** lv, mode="lines+markers",
                                       line=dict(color=WARNA[METODE[2]], width=3)))
            fig.update_layout(height=260, margin=dict(t=10, b=40, l=10, r=10), xaxis_title="Tingkat suhu ℓ",
                              yaxis_title="T")
            st.plotly_chart(fig, width="stretch")
        with b:
            dFs = [-0.001, -0.005, -0.01, -0.02]
            Ts = {"awal (ℓ=0)": T0, "ℓ = 10": T0 * alpha ** 10, "ℓ = 30": T0 * alpha ** 30}
            st.markdown("Peluang menerima solusi lebih buruk, e<sup>ΔF/T</sup>", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame({"ΔF": dFs, **{k_: [np.exp(x / t_) for x in dFs] for k_, t_ in Ts.items()}})
                         .style.format("{:.3f}"), hide_index=True, width="stretch")
        st.markdown("**Restart:** bila solusi terbaik tidak membaik selama 8 tingkat suhu (40 evaluasi), SA kembali ke "
                    "solusi terbaik dan suhu dinaikkan lagi ke T₀.")
