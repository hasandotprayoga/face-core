# Penyangkalan dan Tanggung Jawab Pengguna

> Dokumen ini tersedia dalam bahasa Indonesia (`DISCLAIMER.id.md`) dan bahasa Inggris
> (`DISCLAIMER.md`). Kedua versi sama-sama berlaku. Jika terdapat perbedaan penafsiran, versi bahasa
> Indonesia yang berlaku.

face-core adalah kode sumber untuk deteksi wajah dan verifikasi wajah. Dokumen ini menjelaskan apa
yang disediakan proyek face-core dan apa yang menjadi tanggung jawab setiap pihak yang memakainya
("pengguna", umumnya perusahaan yang membangun produk atau layanan dengan face-core). Dokumen ini
melengkapi, dan tidak menggantikan, lisensi kode [MIT](LICENSE-MIT) dan
[Apache-2.0](LICENSE-APACHE).

## 1. Tanpa jaminan, tanpa tanggung jawab

Kode disediakan **"SEBAGAIMANA ADANYA" ("AS IS")**, tanpa jaminan apa pun, tersurat maupun tersirat,
termasuk jaminan dapat diperdagangkan, kesesuaian untuk tujuan tertentu, ketepatan, dan tidak
melanggar hak pihak lain. Para pembuat dan kontributor dalam keadaan apa pun tidak bertanggung jawab
atas tuntutan, kerugian, atau kewajiban lain yang timbul dari pemakaian face-core, dari model apa
pun yang dipakai bersamanya, atau dari keputusan apa pun yang diambil dengannya. Ketentuan
lengkapnya ada dalam lisensi yang dipilih: MIT (paragraf "THE SOFTWARE IS PROVIDED AS IS") atau
Apache-2.0 (pasal 7 dan 8).

## 2. Bobot model adalah milik pihak ketiga dan tidak didistribusikan oleh proyek ini

face-core membutuhkan dua model ONNX: pendeteksi wajah (YuNet) dan pengenal wajah (SFace). Keduanya
adalah **karya pihak ketiga**. Proyek face-core **tidak** menyertakan, menyimpan di servernya,
menjual, atau mendistribusikannya. Model tidak ada di repositori ini, paket Rust, modul Go, maupun
library biner siap pakai.

Alat bantu (`scripts/download_models.sh`, paket Go `models`, `facecore-models`, dan unduhan otomatis
di `facecore.New`) hanya mengambil file dari sumber aslinya
([opencv_zoo](https://github.com/opencv/opencv_zoo)), dikunci dengan checksum SHA-256, **atas
permintaan tegas pengguna**. Alat bantu menolak mengunduh kecuali pengguna mengatur
`FACECORE_ACCEPT_MODEL_LICENSES=1` (atau opsi yang setara). Dengan melakukannya, pengguna
menyatakan telah membaca dokumen ini dan ketentuan setiap model, dan bahwa **hanya pengguna
sendiri** yang memutuskan apakah ia boleh memakai model itu untuk tujuannya. Pengguna yang tidak
menerima ketentuan ini tidak boleh mengunduh atau memakai model melalui alat bantu tersebut. Versi
face-core sebelum v0.3.0 mengunduh model tanpa meminta persetujuan; versi tersebut telah ditarik
(retracted) dan tidak boleh dipakai.

Persoalan yang diketahui (per Desember 2026; periksa sendiri keadaan terkini):

| Model | Lisensi file yang dinyatakan | Persoalan terbuka |
|---|---|---|
| YuNet `face_detection_yunet_2023mar.onnx` | MIT | dilatih dengan WIDER FACE; syarat pemakaian komersial dataset itu belum diverifikasi |
| SFace `face_recognition_sface_2021dec.onnx` | Apache-2.0 | data latih **tidak didokumentasikan**. Paper SFace memakai CASIA-WebFace, VGGFace2 dan MS-Celeb-1M, yang umumnya berlisensi khusus riset/non-komersial. Boleh tidaknya bobot ini dipakai secara komersial **belum dapat dipastikan** |

Lisensi model yang diberikan penerbitnya belum tentu mencakup hak atas data yang dipakai untuk
melatihnya, dan penerbit juga menyangkal tanggung jawab. Pengguna bertanggung jawab untuk:

- meninjau lisensi dan asal-usul data latih setiap model yang dipakai, dengan penasihat hukum bila
  perlu, sebelum pemakaian komersial atau produksi;
- mengganti model dengan model yang haknya ia miliki, bila diperlukan (`FaceEngine::from_bytes` dan
  `Config.ModelDir` menerima file ONNX lain yang kompatibel). Embedding dari model yang berbeda tidak
  kompatibel, sehingga penggantian model memerlukan pendaftaran ulang wajah.

## 3. Data biometrik dan data pribadi

Foto wajah dan embedding wajah adalah data pribadi, dan di banyak yurisdiksi tergolong data
biometrik yang sensitif (misalnya UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP), dan
GDPR pasal 9). face-core berjalan sepenuhnya di dalam proses milik pengguna: face-core tidak
menyimpan, mencatat, atau mengirim foto, embedding, atau hasil ke mana pun. Karena itu pengguna
adalah pihak yang menentukan tujuan dan cara pemrosesan data (pengendali data), dan bertanggung
jawab atas:

- dasar pemrosesan yang sah dan, bila diwajibkan, persetujuan tegas dari orang yang wajahnya
  diproses;
- pembatasan tujuan, minimalisasi data, batas masa simpan, dan penghapusan;
- keamanan foto dan embedding yang disimpan (misalnya enkripsi saat disimpan dan kontrol akses);
- penilaian dampak, pencatatan kegiatan pemrosesan, serta kewajiban pemberitahuan atau pendaftaran;
- hak orang yang bersangkutan (akses, perbaikan, penghapusan, keberatan).

## 4. Akurasi dan keputusan

Deteksi dan verifikasi wajah bisa salah: salah cocok, salah tidak cocok, dan wajah tidak terdeteksi.
Tingkat kesalahan bergantung pada kualitas gambar, ambang batas, dan populasi, dan dapat berbeda
antar kelompok demografis. Ambang bawaan (0,363) adalah acuan yang dipublikasikan, bukan jaminan.
Pengguna bertanggung jawab untuk:

- menguji akurasi dan bias dengan data yang mewakili pengguna mereka sendiri dan memilih ambang
  batas;
- pemeriksaan keaslian (liveness/anti-spoofing), yang tidak disediakan face-core;
- tidak menjadikan hasil face-core sebagai satu-satunya dasar keputusan yang berakibat hukum atau
  berdampak signifikan serupa terhadap seseorang tanpa peninjauan manusia yang memadai dan cara untuk
  menyanggah keputusan;
- mematuhi aturan sektor yang berlaku untuk verifikasi identitas (misalnya regulasi KYC di sektor
  jasa keuangan).

## 5. Hasil pengukuran bukan jaminan

Angka akurasi, kesesuaian (parity), dan kinerja dalam dokumentasi diukur dengan data uji dan perangkat
keras milik proyek. Angka tersebut hanya menggambarkan pengukuran itu dan bukan janji atas hasil pada
data atau sistem pengguna.

## 6. Perubahan dan bukan nasihat hukum

Dokumen ini dapat diperbarui. Versi yang disertakan dalam rilis face-core yang dipakai pengguna
berlaku untuk rilis tersebut. Dokumen ini menjelaskan cara proyek ini disediakan. Dokumen ini bukan
nasihat hukum. Mintalah nasihat hukum sendiri untuk kasus pemakaian Anda.
