APLIKASI STAR CLASSIFICATION DENGAN STREAMLIT

1. Install Python 3.10 atau lebih baru.
2. Ekstrak folder ZIP.
3. Buka CMD/Terminal pada folder aplikasi.
4. Install library:
   pip install -r requirements.txt
5. Jalankan aplikasi:
   streamlit run app.py
6. Browser akan terbuka. Jika tidak, buka alamat yang tampil di terminal (biasanya http://localhost:8501).
7. Unggah file star_classification.csv pada sidebar kiri.

FITUR:
- EDA: ringkasan, distribusi kelas, statistik, korelasi.
- Preprocessing: membuang kolom ID/metadata yang ditentukan, mengganti -9999 pada u,g,r,i,z menjadi missing, menghapus missing value dan duplikat.
- Model: Decision Tree, Random Forest, KNN.
- Evaluasi: Accuracy, Precision macro, Recall macro, F1 macro, confusion matrix, classification report.
- Prediksi satu objek dan prediksi batch CSV.

CATATAN:
Notebook yang diberikan tidak menyertakan file dataset CSV. Karena itu, dataset perlu diunggah saat aplikasi dijalankan.
