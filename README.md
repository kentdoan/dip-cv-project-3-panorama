# DIP&CV Project 3 – Ghép ảnh toàn cảnh (Panoramic Photos – Image Stitching)

Project môn **Xử lí ảnh số & Thị giác máy tính**.

## Cấu trúc thư mục:

    main.py            ← Cấu hình + chạy 
    pipeline.py        ← pipeline: ghép ảnh, chạy các phương pháp
    preprocessing.py   ← Load ảnh, cylindrical projection
    features.py        ← Trích xuất & so khớp đặc trưng (SIFT / ORB)
    homography.py      ← Ước lượng homography (RANSAC)
    blending.py        ← Weighted blending + Unsharp Masking
    crop.py            ← Cắt viền đen (largest inscribed rectangle)

## Demo

Project này sử dụng **Python Virtual Environment (venv)** 

###  Tạo virtual environment

Tại thư mục gốc của project, chạy:

#### Trên macOS / Linux

```bash
python3 -m venv venv
```

#### Trên Windows

```bash
python -m venv venv
```

Sau lệnh này, một thư mục `venv/` sẽ được tạo.

---

### Kích hoạt virtual environment

#### macOS / Linux

```bash
source venv/bin/activate
```

#### Windows (PowerShell)

```bash
venv\Scripts\Activate.ps1
```

#### Windows (CMD)

```bash
venv\Scripts\activate.bat
```

Khi kích hoạt thành công, ta sẽ thấy `(venv)` xuất hiện ở đầu dòng terminal.

---

### Cài đặt thư viện

Sau khi đã kích hoạt venv, chạy:

```bash
pip install -r requirements.txt
```

---

### Chạy chương trình

```bash
cd dip-cv-project-3-panorama && python main.py
```

Hoặc (nếu là macOS/Linux)

```bash
cd dip-cv-project-3-panorama && python3 main.py
```

---

### Thoát khỏi virtual environment

Khi không dùng nữa:

```bash
deactivate
```

---





