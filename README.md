# Klasifikasi Jenis Anjing 🐶

<p align="center">
  <a href="#" style="margin-right: 8px;">
    <img src="https://img.shields.io/badge/Python-3.6+-blue.svg?style=flat-square" alt="Python Version">
  </a>
  <a href="#" style="margin-right: 8px;">
    <img src="https://img.shields.io/badge/TensorFlow-2.x-orange.svg?style=flat-square" alt="TensorFlow Version">
  </a>
  <a href="#" style="margin-right: 8px;">
    <img src="https://img.shields.io/badge/React-17.x-brightgreen.svg?style=flat-square" alt="React Version">
  </a>
  <a href="#" style="margin-right: 8px;">
    <img src="https://img.shields.io/badge/Docker-latest-blueviolet.svg?style=flat-square" alt="Docker">
  </a>
</p>

Proyek ini adalah aplikasi klasifikasi jenis anjing berbasis deep learning yang dibangun dengan Python, TensorFlow, dan React. Aplikasi ini memungkinkan pengguna untuk mengunggah gambar anjing dan secara otomatis memprediksi jenis anjing tersebut. Dengan arsitektur yang modular dan menggunakan Docker untuk penyebaran yang mudah, proyek ini adalah contoh yang bagus untuk menggabungkan machine learning dengan pengembangan web modern.

## Fitur Utama ✨

*   **Akurasi Tinggi 🎯**: Model deep learning yang dilatih untuk mengklasifikasikan berbagai jenis anjing dengan tingkat akurasi yang tinggi.
*   **Antarmuka Pengguna Interaktif 🖼️**: Front-end berbasis React menyediakan pengalaman pengguna yang mudah dan responsif.
*   **Penyebaran Mudah 📦**: Dukungan Docker dan Docker Compose untuk penyebaran yang mudah di berbagai lingkungan.
*   **Skalabilitas ☁️**: Dirancang untuk skalabilitas, memungkinkan penanganan lalu lintas tinggi dengan mudah.
*   **Dapat Diperluas ➕**: Arsitektur modular memungkinkan penambahan fitur dan peningkatan di masa mendatang.

## Tech Stack 🛠️

*   🐍 **Python**: Bahasa pemrograman utama.
*   🧠 **TensorFlow**: Framework deep learning.
*   ⚛️ **React**: Library JavaScript untuk membangun antarmuka pengguna.
*   🐳 **Docker**: Platform kontainerisasi.
*   🐳 **Docker Compose**: Alat untuk mendefinisikan dan menjalankan aplikasi multi-kontainer Docker.

## Instalasi & Menjalankan 🚀

1.  Clone repositori:
    ```bash
    git clone https://github.com/EevnxyEgo/Deep-Learning-Final-Project_Dog-Breed-Classification
    ```

2.  Masuk ke direktori:
    ```bash
    cd Deep-Learning-Final-Project_Dog-Breed-Classification
    ```

3.  Bangun dan jalankan dengan Docker Compose (Disarankan):
    ```bash
    docker-compose up --build
    ```
    Atau, jika Anda ingin menjalankan backend dan frontend secara terpisah:

    *   **Backend (Python/TensorFlow):**
        ```bash
        cd Dog_breed_classification
        pip install -r requirements.txt  # Jika ada file requirements.txt, jika tidak, install dependensi yang dibutuhkan satu per satu
        python app.py # atau python app1.py, tergantung file mana yang ingin dijalankan
        ```

    *   **Frontend (React):**
        ```bash
        cd Dog_breed_classification/frontend
        npm install
        npm start
        ```

## Cara Berkontribusi 🤝

1.  Fork repositori ini.
2.  Buat branch untuk fitur Anda: `git checkout -b feature/nama-fitur`
3.  Lakukan commit perubahan Anda: `git commit -m 'Tambahkan fitur baru'`
4.  Dorong ke branch: `git push origin feature/nama-fitur`
5.  Buat Pull Request.

## Lisensi 📄

Proyek ini tidak memiliki lisensi spesifik yang ditentukan.


---
README.md ini dihasilkan secara otomatis oleh [README.MD Generator](https://github.com/emRival) — dibuat dengan ❤️ oleh [emRival](https://github.com/emRival)
