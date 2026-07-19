# requirements.txt — dependencies untuk MENJALANKAN aplikasi Streamlit
# (app/app.py). Sengaja diperkecil & di-pin agar instalasi di Streamlit
# Community Cloud stabil. Model yang tersimpan (models/best_model.pkl)
# adalah model scikit-learn biasa, jadi xgboost/shap TIDAK dibutuhkan
# untuk menjalankan aplikasi ini — hanya dibutuhkan kalau kamu ingin
# retraining/eksperimen lain secara lokal (lihat requirements-dev.txt).

pandas==2.2.2
numpy==1.26.4
scikit-learn==1.4.2
matplotlib==3.8.4
joblib==1.4.2
streamlit==1.35.0
wordcloud==1.9.3
