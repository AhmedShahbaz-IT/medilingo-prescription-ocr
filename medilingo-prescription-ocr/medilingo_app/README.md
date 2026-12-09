# MediScript AI 💊
**Multilingual Handwritten Prescription Recognition**

A premium Streamlit-based UI wrapping the YOLOv8 + Qwen2.5-VL pipeline from
`Untitled63.ipynb`. The ML logic is **unchanged** — only the frontend is new.

---

## 📂 Folder structure

```
mediscript_app/
├── app.py              ← Streamlit UI (run this)
├── backend.py          ← All ML functions, copied verbatim from the notebook
├── requirements.txt
├── README.md
└── weights/
    └── best.pt         ← (you place this here — see below)
```

---

## 1) System prerequisites

You need **Tesseract OCR** installed at the system level (Python's `pytesseract`
is just a binding — it shells out to the `tesseract` binary).

**Ubuntu / Debian / WSL:**
```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-urd
```

**macOS:**
```bash
brew install tesseract tesseract-lang
```

**Windows:**
- Download installer: https://github.com/UB-Mannheim/tesseract/wiki
- During install, tick the "Urdu" + "English" language data.
- Add the install folder (typically `C:\Program Files\Tesseract-OCR`) to your `PATH`.

---

## 2) Install Python dependencies

Python **3.10 or 3.11** is recommended (matches the notebook's Colab environment).

```bash
# (recommended) make a fresh venv
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install
pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU users:** install the CUDA-matching PyTorch wheel from
> https://pytorch.org/get-started/locally/ **before** running the `pip install -r`
> above, otherwise pip may install the CPU wheel.

---

## 3) Drop in your trained weights

The notebook trains a fine-tuned YOLOv8 detector and saves it as
`fyp_out/detector/field_detector/weights/best.pt` on Colab. Download that file
and copy it into the `weights/` folder of this app:

```
mediscript_app/weights/best.pt
```

If `best.pt` is missing, the app **will still run** but it falls back to the
generic pretrained `yolov8s.pt`, which detects people / cars / etc. — not
medical fields. The app shows a clear yellow warning in that case.

---

## 4) Run the app

```bash
streamlit run app.py
```

Streamlit will open `http://localhost:8501` in your browser. That's it — single
file, single command. No separate frontend / backend merge.

> **First run note:** the very first prescription you analyze will download
> the Qwen2.5-VL-3B model weights (~7 GB) from Hugging Face. This is a one-time
> download — subsequent runs use the cached copy in `~/.cache/huggingface/`.
> If you don't want the VLM, toggle it off on the **Upload** page and the app
> will use Tesseract only.

---

## 🧭 What's where in the UI

| Page          | What it does                                                            |
|---------------|-------------------------------------------------------------------------|
| **Home**      | Landing page — hero, workflow, features, tech stack                     |
| **Dashboard** | Live stats from your session: runs, fields, OCR conf, language mix      |
| **Upload**    | Drop a prescription image (or use camera) → run pipeline                |
| **Detection** | Annotated image with YOLO boxes + every detected field with confidence  |
| **Prescription** | Clean clinical view: patient · vitals · diagnosis · medicines        |
| **JSON**      | Full structured output, downloadable as `.json`                         |
| **Analytics** | Per-session aggregates: field frequency, engine usage, run history      |
| **Settings**  | Model paths, default confidence, VLM toggle, system info                |

---

## 🛠 Troubleshooting

- **"numpy.dtype size changed" on import** — same issue the notebook warns about.
  Make sure NumPy is pinned to `1.26.4`:
  ```bash
  pip install "numpy==1.26.4" --force-reinstall
  ```
- **`pytesseract.TesseractNotFoundError`** — Tesseract isn't on your `PATH`. See step 1.
- **VLM download is too slow / no internet** — toggle "Use VLM" off on the Upload
  page. The pipeline will use Tesseract only (lower accuracy on handwriting, but
  doesn't require the 7 GB download).
- **Out of memory on detection** — open **Settings** → drop "Detection image size"
  from 1280 to 960 or 640.

---

## 📝 What changed from the notebook

Only frontend / cosmetic things. ML logic is byte-for-byte preserved:

| Notebook                                | App                                  |
|-----------------------------------------|--------------------------------------|
| Colab `!pip install …`                  | `requirements.txt`                   |
| `google.colab.drive.mount()`            | removed (local paths)                |
| `/content/...` hardcoded paths          | `CFG.WORK_DIR` / `CFG.WEIGHTS_DIR`   |
| `matplotlib.pyplot.show()` in inference | `st.image()` in Streamlit            |
| `gr.Blocks(...).launch(...)`            | Streamlit multi-page sidebar         |
| Auto-training on first run              | Training is now optional/external    |

All inference functions — `detect_fields`, `ocr_crop`, `_vlm_read`, `_tess_read`,
`build_structured`, `group_medicines`, `split_dose_freq_dur`, `clean_text`,
`prep_crop`, the `FIELD_PROMPT` dict, the `CANON_CLASSES` list — are copied as-is.
