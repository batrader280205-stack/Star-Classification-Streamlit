import io
import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

RANDOM_STATE = 42
DROP_COLUMNS = [
    "obj_ID", "spec_obj_ID", "run_ID", "rerun_ID",
    "cam_col", "field_ID", "plate", "MJD", "fiber_ID"
]
PHOTO_COLUMNS = ["u", "g", "r", "i", "z"]
REQUIRED_COLUMNS = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift", "class"]

# Angka ringkasan yang terlihat pada grafik notebook Google Colab yang diunggah.
# Ditampilkan sebagai referensi hasil notebook; evaluasi Streamlit tetap dihitung ulang
# dari dataset dan parameter yang dipilih pengguna.
NOTEBOOK_FEATURE_IMPORTANCE = {
    "redshift": 60.92, "z": 9.51, "g": 7.76, "i": 7.40,
    "u": 6.73, "r": 4.69, "alpha": 1.49, "delta": 1.49
}
NOTEBOOK_METRICS = pd.DataFrame([
    {"Algoritma": "Decision Tree", "Accuracy": 96.64, "Precision": 96.10, "Recall": 96.15, "F1-Score": 96.13},
    {"Algoritma": "Random Forest", "Accuracy": 97.98, "Precision": 98.02, "Recall": 97.29, "F1-Score": 97.64},
    {"Algoritma": "KNN", "Accuracy": 94.09, "Precision": 93.99, "Recall": 92.98, "F1-Score": 93.46},
])

st.set_page_config(page_title="Star Classification", page_icon="🌌", layout="wide")

st.title("🌌 Star Classification Dashboard")
st.caption("Aplikasi klasifikasi objek astronomi — GALAXY, STAR, dan QSO")
st.markdown(
    "Unggah dataset **star_classification.csv** untuk melihat ringkasan data, "
    "melakukan preprocessing, melatih model, mengevaluasi performa, dan mencoba prediksi."
)

@st.cache_data(show_spinner=False)
def load_csv(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))

def prepare_data(raw):
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing_cols))

    data = raw.copy()
    existing_drop = [c for c in DROP_COLUMNS if c in data.columns]
    data = data.drop(columns=existing_drop)

    for col in PHOTO_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].replace(-9999, np.nan)

    numeric_features = [c for c in data.columns if c != "class"]
    for col in numeric_features:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    before = len(data)
    data = data.dropna().drop_duplicates().reset_index(drop=True)
    removed = before - len(data)

    if data["class"].nunique() < 2:
        raise ValueError("Dataset harus memiliki minimal dua kelas pada kolom class.")
    return data, existing_drop, removed

def train_and_evaluate(data, test_size, n_estimators, n_neighbors):
    X = data.drop(columns="class")
    y_text = data["class"].astype(str)
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_text)

    counts = pd.Series(y_text).value_counts()
    if counts.min() < 2:
        raise ValueError("Setiap kelas minimal harus memiliki 2 baris agar bisa dibagi secara stratified.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE), X_train, X_test),
        "Random Forest": (RandomForestClassifier(
            n_estimators=n_estimators, random_state=RANDOM_STATE, n_jobs=-1
        ), X_train, X_test),
        "KNN": (KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-1),
                X_train_scaled, X_test_scaled)
    }

    trained, predictions, rows, times = {}, {}, [], {}
    for name, (model, xtr, xte) in models.items():
        start = time.time()
        model.fit(xtr, y_train)
        train_time = time.time() - start
        pred = model.predict(xte)
        trained[name] = model
        predictions[name] = pred
        times[name] = train_time
        rows.append({
            "Algoritma": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
            "F1-Score (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
            "Waktu training (detik)": train_time
        })

    metrics = pd.DataFrame(rows).sort_values("F1-Score (macro)", ascending=False)
    return X, y_test, encoder, scaler, trained, predictions, metrics, times

with st.sidebar:
    st.header("⚙️ Pengaturan")
    uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"])
    test_size = st.slider("Proporsi data testing", 0.1, 0.4, 0.2, 0.05)
    n_estimators = st.slider("Jumlah pohon Random Forest", 50, 300, 100, 25)
    n_neighbors = st.slider("Jumlah tetangga KNN", 1, 15, 5, 2)
    st.caption("Random state: 42 | Split: stratified")

if uploaded is None:
    st.info("Silakan unggah file **star_classification.csv** melalui panel di sebelah kiri.")
    st.subheader("Fitur aplikasi")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Eksplorasi data**\n\nUkuran data, tipe kolom, distribusi kelas, dan kualitas data.")
    c2.markdown("**2. Machine learning**\n\nDecision Tree, Random Forest, dan KNN.")
    c3.markdown("**3. Prediksi**\n\nPrediksi satu objek atau banyak baris dari file CSV.")
    st.stop()

try:
    raw_df = load_csv(uploaded.getvalue())
    clean_df, dropped_cols, removed_rows = prepare_data(raw_df)
except Exception as e:
    st.error(f"Dataset tidak dapat diproses: {e}")
    st.stop()

st.success(f"Dataset berhasil dibaca: {len(raw_df):,} baris awal.")
tab_eda, tab_model, tab_predict, tab_data = st.tabs(
    ["📊 Exploratory Data Analysis", "🤖 Model & Evaluasi", "🔭 Prediksi", "🧾 Data"]
)

with tab_eda:
    st.subheader("Ringkasan dataset")
    a, b, c, d = st.columns(4)
    a.metric("Baris awal", f"{len(raw_df):,}")
    b.metric("Baris setelah cleaning", f"{len(clean_df):,}")
    c.metric("Kolom awal", len(raw_df.columns))
    d.metric("Baris dibuang", f"{removed_rows:,}")
    st.caption("Inti: bandingkan jumlah baris sebelum dan sesudah cleaning; angka baris dibuang menunjukkan data yang terhapus.")

    st.write("Kolom metadata/ID yang dibuang:", ", ".join(dropped_cols) if dropped_cols else "Tidak ada")
    left, right = st.columns(2)
    with left:
        st.markdown("**Distribusi kelas**")
        counts = clean_df["class"].value_counts()
        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax)
        ax.set_xlabel("Kelas")
        ax.set_ylabel("Jumlah observasi")
        ax.set_title("Distribusi Kelas Objek Astronomi")
        st.pyplot(fig)
    with right:
        st.markdown("**Persentase kelas**")
        st.dataframe((counts / counts.sum() * 100).rename("Persentase (%)").round(2), use_container_width=True)
        st.caption("Persentase menunjukkan bagian masing-masing kelas dari seluruh data bersih.")

    st.markdown("**Statistik deskriptif fitur numerik**")
    st.dataframe(clean_df.drop(columns="class").describe().T, use_container_width=True)
    st.caption("Ringkas: mean = rata-rata, std = standar deviasi, min = nilai terkecil, max = nilai terbesar.")

    st.markdown("**Korelasi fitur numerik**")
    eda_features = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift"]
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        clean_df[eda_features].corr(), annot=True, fmt=".2f",
        cmap="coolwarm", vmin=-1, vmax=1, center=0, ax=ax
    )
    ax.set_title("Korelasi Pearson Antar Fitur Astronomi")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Angka pada setiap sel adalah koefisien korelasi Pearson. Korelasi menunjukkan hubungan linear, bukan sebab-akibat.")

    st.divider()
    st.subheader("Visualisasi EDA dari notebook")

    st.markdown("**1. Distribusi Fitur Astronomi**")
    st.caption("Histogram delapan fitur numerik, menggunakan 40 bin seperti notebook. Sumbu Y menunjukkan jumlah observasi.")
    fig, axes = plt.subplots(3, 3, figsize=(13, 9))
    for ax, feature in zip(axes.flat, eda_features):
        ax.hist(clean_df[feature].dropna(), bins=40, color="#3978c6", edgecolor="white")
        ax.set_title(feature)
        ax.set_ylabel("Frekuensi")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
    axes.flat[-1].axis("off")
    fig.suptitle("Distribusi Fitur Astronomi", fontsize=14, fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**2. Perbandingan Redshift Berdasarkan Kelas**")
    redshift_summary = clean_df.groupby("class")["redshift"].agg(
        Minimum="min", Median="median", Rata_rata="mean", Maksimum="max"
    ).reindex(["STAR", "GALAXY", "QSO"])
    left_red, right_red = st.columns([1.35, 1])
    with left_red:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(data=clean_df, x="class", y="redshift",
                    order=["STAR", "GALAXY", "QSO"], ax=ax)
        ax.set_title("Perbandingan Redshift Berdasarkan Kelas")
        ax.set_xlabel("Kelas")
        ax.set_ylabel("Redshift")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right_red:
        st.dataframe(redshift_summary.style.format("{:.6f}"), use_container_width=True)
        st.caption("Median pada notebook: STAR mendekati 0, GALAXY sekitar 0,456, dan QSO sekitar 1,617.")

    st.markdown("**3. Korelasi Pearson Antar Fitur Astronomi**")
    st.caption("Matriks korelasi ditampilkan kembali dengan angka dua desimal agar nilainya mudah dibaca.")

    st.markdown("**4. Diagram Sebar Indeks Warna (5.000 Observasi)**")
    color_sample = clean_df.sample(n=min(5000, len(clean_df)), random_state=42).copy()
    color_sample["u-g"] = color_sample["u"] - color_sample["g"]
    color_sample["g-r"] = color_sample["g"] - color_sample["r"]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=color_sample, x="u-g", y="g-r", hue="class",
                    alpha=0.5, s=15, ax=ax)
    ax.set_title("Diagram Sebar Indeks Warna (5.000 Observasi)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Setiap titik mewakili satu objek; warna menunjukkan kelas QSO, STAR, atau GALAXY.")

    st.divider()
    st.subheader("Hasil numerik pada notebook (sesuai foto)")

    st.markdown("**5. Tingkat Kepentingan Fitur (Random Forest)**")
    importance_df = pd.DataFrame(
        {"Fitur": list(NOTEBOOK_FEATURE_IMPORTANCE.keys()),
         "Importance (%)": list(NOTEBOOK_FEATURE_IMPORTANCE.values())}
    ).sort_values("Importance (%)", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(importance_df["Fitur"], importance_df["Importance (%)"], color="steelblue")
    ax.bar_label(bars, labels=[f"{v:.2f}%" for v in importance_df["Importance (%)"]], padding=4)
    ax.set_xlim(0, 70)
    ax.set_xlabel("Importance (%)")
    ax.set_title("Tingkat Kepentingan Fitur (Random Forest)")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(
        importance_df.sort_values("Importance (%)", ascending=False).reset_index(drop=True)
        .style.format({"Importance (%)": "{:.2f}%"}),
        use_container_width=True
    )

    st.markdown("**6. Perbandingan Performa Algoritma Machine Learning**")
    st.caption("Angka pada grafik dan tabel ini disalin dari hasil evaluasi yang terlihat pada foto notebook. Hasil pelatihan langsung di Streamlit dihitung kembali pada tab Model & Evaluasi.")
    notebook_chart = NOTEBOOK_METRICS.set_index("Algoritma")
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    fig, ax = plt.subplots(figsize=(12, 6))
    notebook_chart[metric_names].plot(kind="bar", ax=ax, width=0.75)
    for container in ax.containers:
        labels = [f"{v:.2f}%" for v in container.datavalues]
        ax.bar_label(container, labels=labels, padding=4, fontsize=9, fontweight="bold")
    ax.set_title("Perbandingan Performa Algoritma Machine Learning")
    ax.set_xlabel("Algoritma")
    ax.set_ylabel("Nilai Evaluasi (%)")
    ax.set_ylim(0, 112)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_yticks(range(0, 101, 10))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 10)])
    ax.legend(title="Metrik Evaluasi")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(NOTEBOOK_METRICS.set_index("Algoritma").style.format("{:.2f}%"), use_container_width=True)

with tab_model:
    st.subheader("Pelatihan dan evaluasi model")
    st.caption("Decision Tree dan Random Forest menggunakan fitur tanpa scaling; KNN menggunakan StandardScaler yang di-fit hanya pada data training.")
    if st.button("🚀 Latih dan evaluasi ketiga model", type="primary"):
        try:
            with st.spinner("Melatih model..."):
                result = train_and_evaluate(clean_df, test_size, n_estimators, n_neighbors)
            X, y_test, encoder, scaler, trained, predictions, metrics, times = result
            st.session_state["training_result"] = {
                "feature_names": list(X.columns),
                "encoder": encoder,
                "scaler": scaler,
                "models": trained,
                "metrics": metrics,
                "y_test": y_test,
                "predictions": predictions,
                "classes": list(encoder.classes_)
            }
        except Exception as e:
            st.error(f"Pelatihan gagal: {e}")

    result = st.session_state.get("training_result")
    if result:
        st.markdown("**Perbandingan metrik**")
        st.dataframe(result["metrics"].style.format({
            "Accuracy": "{:.4f}", "Precision (macro)": "{:.4f}",
            "Recall (macro)": "{:.4f}", "F1-Score (macro)": "{:.4f}",
            "Waktu training (detik)": "{:.2f}"
        }), use_container_width=True)
        st.caption("Fokus perbandingan: Accuracy, Precision, Recall, F1-Score (semakin tinggi semakin baik); waktu training (semakin kecil semakin cepat).")
        best = result["metrics"].iloc[0]
        st.success(f"Model terbaik berdasarkan F1-Score macro: {best['Algoritma']} ({best['F1-Score (macro)']:.4f})")

        # Grafik perbandingan metrik seperti pada Google Colab
        st.markdown("**Perbandingan Performa Algoritma Machine Learning**")
        metric_columns = [
            "Accuracy",
            "Precision (macro)",
            "Recall (macro)",
            "F1-Score (macro)"
        ]
        chart_data = result["metrics"].set_index("Algoritma")[metric_columns]

        fig, ax = plt.subplots(figsize=(11, 5))
        chart_data.plot(kind="bar", ax=ax, width=0.78)
        ax.set_title("Perbandingan Performa Algoritma Machine Learning")
        ax.set_xlabel("Algoritma")
        ax.set_ylabel("Nilai Evaluasi (%)")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value * 100:.0f}%"))
        ax.legend(title="Metrik Evaluasi", loc="lower right")
        for container in ax.containers:
            ax.bar_label(
                container,
                labels=[f"{v * 100:.2f}%" for v in container.datavalues],
                padding=3, fontsize=8
            )
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if "Random Forest" in result["models"]:
            st.markdown("**Kepentingan fitur Random Forest dari pelatihan Streamlit**")
            rf_importance = pd.Series(
                result["models"]["Random Forest"].feature_importances_,
                index=result["feature_names"]
            ).sort_values(ascending=False) * 100
            fig, ax = plt.subplots(figsize=(9, 5))
            bars = ax.barh(rf_importance.index[::-1], rf_importance.values[::-1], color="steelblue")
            ax.bar_label(bars, labels=[f"{v:.2f}%" for v in rf_importance.values[::-1]], padding=4)
            ax.set_xlabel("Importance (%)")
            ax.set_title("Tingkat Kepentingan Fitur (Random Forest)")
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(
                rf_importance.rename("Importance (%)").to_frame().style.format("{:.2f}%"),
                use_container_width=True
            )

        model_name = st.selectbox("Pilih model untuk melihat detail", list(result["models"].keys()))
        y_pred = result["predictions"][model_name]
        labels = np.arange(len(result["classes"]))
        cm = confusion_matrix(result["y_test"], y_pred, labels=labels)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=result["classes"], yticklabels=result["classes"], ax=ax)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Label sebenarnya")
        ax.set_title(f"Confusion Matrix — {model_name}")
        st.pyplot(fig)
        st.caption("Confusion Matrix: diagonal = prediksi benar; angka di luar diagonal = prediksi salah.")

        report = classification_report(
            result["y_test"], y_pred, labels=labels,
            target_names=result["classes"], output_dict=True, zero_division=0
        )
        st.markdown("**Classification report**")
        st.dataframe(pd.DataFrame(report).T, use_container_width=True)
        st.caption("Classification Report: precision = ketepatan prediksi; recall = data kelas yang berhasil ditemukan; f1-score = keseimbangan keduanya; support = jumlah data per kelas.")

with tab_predict:
    st.subheader("Prediksi objek astronomi")
    result = st.session_state.get("training_result")
    if not result:
        st.warning("Latih model terlebih dahulu pada tab **Model & Evaluasi**.")
    else:
        model_choice = st.selectbox("Model prediksi", list(result["models"].keys()), key="predict_model")
        features = result["feature_names"]
        st.markdown("Masukkan nilai fitur untuk satu objek:")
        values = {}
        cols = st.columns(2)
        for idx, feature in enumerate(features):
            with cols[idx % 2]:
                default = float(clean_df[feature].median())
                values[feature] = st.number_input(feature, value=default, format="%.6f", key=f"single_{feature}")
        if st.button("Prediksi objek", type="primary"):
            row = pd.DataFrame([values], columns=features)
            model = result["models"][model_choice]
            model_input = result["scaler"].transform(row) if model_choice == "KNN" else row
            pred = model.predict(model_input)[0]
            st.success(f"Hasil prediksi: **{result['encoder'].inverse_transform([pred])[0]}**")
            st.caption("Hasil menunjukkan kelas objek yang dipilih model berdasarkan fitur yang dimasukkan.")

        st.divider()
        st.markdown("**Prediksi banyak data dari CSV**")
        pred_file = st.file_uploader("Unggah CSV berisi fitur objek (tanpa kolom class juga boleh)", type=["csv"], key="predict_csv")
        if pred_file is not None:
            try:
                batch = pd.read_csv(pred_file)
                missing = [f for f in features if f not in batch.columns]
                if missing:
                    st.error("Fitur yang belum ada: " + ", ".join(missing))
                else:
                    batch_features = batch[features].copy()
                    for col in features:
                        batch_features[col] = pd.to_numeric(batch_features[col], errors="coerce")
                    if batch_features.isna().any().any():
                        st.error("File prediksi mengandung nilai kosong atau non-numerik pada fitur.")
                    else:
                        model = result["models"][model_choice]
                        model_input = result["scaler"].transform(batch_features) if model_choice == "KNN" else batch_features
                        pred = model.predict(model_input)
                        output = batch.copy()
                        output["hasil_prediksi"] = result["encoder"].inverse_transform(pred)
                        st.dataframe(output.head(100), use_container_width=True)
                        st.download_button(
                            "⬇️ Unduh hasil prediksi CSV",
                            output.to_csv(index=False).encode("utf-8"),
                            file_name="hasil_prediksi_star.csv",
                            mime="text/csv"
                        )
            except Exception as e:
                st.error(f"Gagal memproses file prediksi: {e}")

with tab_data:
    st.subheader("Pratinjau data setelah preprocessing")
    st.write(f"Ukuran data bersih: **{clean_df.shape[0]:,} baris × {clean_df.shape[1]} kolom**")
    st.dataframe(clean_df.head(100), use_container_width=True)
    st.caption("Tabel menampilkan maksimal 100 baris pertama dari dataset yang sudah dibersihkan.")
    st.download_button(
        "⬇️ Unduh dataset bersih",
        clean_df.to_csv(index=False).encode("utf-8"),
        file_name="star_cleaned.csv",
        mime="text/csv"
    )

st.divider()
st.caption("Catatan: aplikasi mengikuti alur preprocessing notebook: membuang kolom ID/metadata yang ditentukan, mengubah nilai -9999 pada fitur fotometri menjadi missing value, menghapus baris missing value dan duplikat, lalu membagi data secara stratified 80:20 secara default.")
