"""
MediScript AI — Backend Pipeline
================================
All ML pipeline functions extracted VERBATIM from the original notebook
(Untitled63.ipynb). Logic, model loading, prompts, parsing rules — unchanged.

The only Colab-specific bits removed:
  - !pip install lines (moved to requirements.txt)
  - google.colab.drive.mount (paths now local/configurable)
  - matplotlib.pyplot.show in inference helpers (UI handles display)
  - Auto-training on first run (training is now an optional script)

Inference path (the part the Streamlit app uses):
  load_detector() -> detect_fields() -> ocr_crop() -> build_structured()
"""

# ============================================================
# CELL 1 (adapted) — Imports & Setup
# ============================================================
import os
os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"]    = "disabled"

import re, io, json, glob, time, random, unicodedata
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# CELL 2 (adapted) — Config & Paths
# ============================================================
class CFG:
    # ---- detector ----
    YOLO_MODEL = "yolov8s.pt"          # fallback pretrained (will load if no fine-tuned weights)
    IMG_SIZE   = 1280
    EPOCHS_DET = 150
    BATCH_DET  = 4

    # ---- OCR engine ----
    USE_VLM    = True
    VLM_MODEL  = "Qwen/Qwen2.5-VL-3B-Instruct"
    CRNN_CKPT  = ""

    # ---- local paths (no Colab) ----
    WORK_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work_dir")
    WEIGHTS_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
    # Drop your trained weights file here (from Colab): weights/best.pt
    BEST_WEIGHTS = os.path.join(WEIGHTS_DIR, "best.pt")

os.makedirs(CFG.WORK_DIR, exist_ok=True)
os.makedirs(CFG.WEIGHTS_DIR, exist_ok=True)


# ============================================================
# CELL 4 (adapted) — Canonical classes
# ============================================================
CANON_CLASSES = ["name","age","gender","date","diagnosis","history","bp","temp","weight",
                 "block","medicine_type","medicine_name","medicine_power","medicine_dose"]
CANON_ID = {c:i for i,c in enumerate(CANON_CLASSES)}
CANON    = {i:c for i,c in enumerate(CANON_CLASSES)}
CLASS_NAMES = CANON_CLASSES


# ============================================================
# CELL 8 — OCR preprocessing & engines (VLM default; Tesseract fallback)
# ============================================================
import pytesseract
URDU_RANGE = r"\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"


def clean_text(t, keep_urdu=True):
    t = unicodedata.normalize("NFC", str(t)).strip()
    t = re.sub(r"[ \t]+", " ", t)
    if not keep_urdu:
        t = re.sub(rf"[{URDU_RANGE}]", "", t)
    return t.strip()


def detect_lang(t):
    ur = re.search(rf"[{URDU_RANGE}]", t or "")
    en = re.search(r"[A-Za-z]",        t or "")
    return "Mixed" if (ur and en) else ("Urdu" if ur else "English" if en else "Unknown")


def prep_crop(crop_bgr, pad=8, upscale=2.0):
    """Pad + upscale + denoise + CLAHE. Helps both VLM and Tesseract on faint scans."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=int(np.median(g)))
    g = cv2.resize(g, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    g = cv2.fastNlMeansDenoising(g, h=7)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(g)
    return g


# ---- VLM (Qwen2.5-VL) with FIELD-AWARE prompts ----
_VLM = {"m": None, "p": None}

FIELD_PROMPT = {
 "medicine_name":  "This is a handwritten medicine/brand name (English). Output ONLY the name, nothing else.",
 "medicine_power": "Output ONLY the drug strength like '20mg', '500mg', '5ml'. Just the value.",
 "medicine_type":  "Output ONLY the dosage form abbreviation: Tab, Cap, Syp, Inj, or similar.",
 "medicine_dose":  "This may contain Urdu and/or numbers like '1+1+1' or '1x3 5days'. Transcribe EXACTLY. Keep Urdu in Urdu. Do NOT translate.",
 "name":           "Output ONLY the patient name as written.",
 "age":            "Output ONLY the age number.",
 "gender":         "Output ONLY: Male or Female.",
 "date":           "Output ONLY the date as written.",
 "diagnosis":      "Transcribe the diagnosis text exactly as written (English).",
 "history":        "Transcribe the history text exactly as written.",
 "bp":             "Output ONLY the blood pressure like '120/80'.",
 "temp":           "Output ONLY the temperature number.",
 "weight":         "Output ONLY the weight like '62kg' or '62'.",
}


def _load_vlm():
    if _VLM["m"] is None:
        from transformers import AutoProcessor, AutoModelForImageTextToText
        print("Loading VLM:", CFG.VLM_MODEL, "(first call downloads weights — can take a while)...")
        _VLM["p"] = AutoProcessor.from_pretrained(CFG.VLM_MODEL, trust_remote_code=True)
        _VLM["m"] = AutoModelForImageTextToText.from_pretrained(
            CFG.VLM_MODEL, torch_dtype="auto", device_map="auto", trust_remote_code=True
        )
    return _VLM["m"], _VLM["p"]


def _vlm_read(crop_bgr, field):
    m, p = _load_vlm()
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    instr = FIELD_PROMPT.get(field, "Transcribe the handwriting exactly. Keep Urdu in Urdu; do not translate.")
    msg = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": instr}]}]
    txt = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    try:
        from qwen_vl_utils import process_vision_info
        imgs, _ = process_vision_info(msg)
    except Exception:
        imgs = [pil]
    inp = p(text=[txt], images=imgs, return_tensors="pt").to(m.device)
    with torch.no_grad():
        out = m.generate(**inp, max_new_tokens=40, do_sample=False)
    res = p.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    res = res.strip().strip('"').strip("'").split("\n")[0]
    return res, 0.85


def _tess_read(crop_bgr, field):
    g = prep_crop(crop_bgr)
    if g is None:
        return "", 0.0
    lang = {"medicine_dose": "urd+eng", "diagnosis": "eng", "history": "eng"}.get(field, "eng")
    cfg  = "--psm 7" if field in ("age", "temp", "bp", "weight", "medicine_power", "medicine_type") else "--psm 6"
    try:
        data  = pytesseract.image_to_data(g, lang=lang, config=cfg, output_type=pytesseract.Output.DICT)
        words = [w for w in data["text"] if w.strip()]
        confs = [int(c) for c in data["conf"] if str(c).lstrip("-").isdigit() and int(c) >= 0]
        return " ".join(words).strip(), (np.mean(confs) / 100 if confs else 0.0)
    except Exception:
        return "", 0.0


def ocr_crop(crop_bgr, field="medicine_name"):
    """Read one field crop -> (text, confidence, engine). VLM first, Tesseract fallback."""
    if crop_bgr is None or crop_bgr.size == 0:
        return "", 0.0, "none"
    if CFG.USE_VLM:
        try:
            t, c = _vlm_read(crop_bgr, field)
            if t:
                return clean_text(t), c, "vlm"
        except Exception as e:
            print("VLM error -> tesseract:", str(e)[:80])
    t, c = _tess_read(crop_bgr, field)
    return clean_text(t), c, "tesseract"


# ============================================================
# CELL 6/7 (adapted) — Detector loading
# ============================================================
def load_detector(weights_path=None):
    """
    Load YOLO detector. Order of preference:
      1) `weights_path` argument if given and exists
      2) CFG.BEST_WEIGHTS (weights/best.pt — drop your fine-tuned file here)
      3) CFG.YOLO_MODEL (pretrained yolov8s.pt — will run but won't detect medical fields)
    Returns (detector, weights_used, is_fine_tuned).
    """
    from ultralytics import YOLO
    try:
        from ultralytics import settings as yolo_settings
        yolo_settings.update({"wandb": False, "comet": False, "mlflow": False, "dvc": False})
    except Exception:
        pass

    candidates = []
    if weights_path:
        candidates.append(weights_path)
    candidates.append(CFG.BEST_WEIGHTS)
    candidates.append(CFG.YOLO_MODEL)

    for w in candidates:
        if not w:
            continue
        if w == CFG.YOLO_MODEL or os.path.exists(w):
            print(f"Loading detector: {w}")
            model = YOLO(w)
            is_fine_tuned = (w != CFG.YOLO_MODEL)
            return model, w, is_fine_tuned

    raise RuntimeError("No detector weights available.")


# ============================================================
# CELL 9 — Field detection + OCR pipeline
# ============================================================
def detect_fields(detector, image_bgr, conf_thres=0.25):
    """Run detector -> list of field dicts with normalized centers + pixel bbox + OCR text."""
    H, W = image_bgr.shape[:2]
    res = detector.predict(
        source=image_bgr, imgsz=CFG.IMG_SIZE, conf=conf_thres,
        device=0 if DEVICE == "cuda" else "cpu", verbose=False,
    )[0]

    fields = []
    for b in res.boxes:
        cid      = int(b.cls[0])
        det_conf = float(b.conf[0])
        field    = CANON.get(cid, "_skip")
        if field == "_skip":
            continue
        x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
        crop = image_bgr[max(0, y0):y1, max(0, x0):x1]
        text, ocr_conf, engine = ("", 0.0, "none")
        if field != "block":                # blocks are containers; we don't OCR them
            text, ocr_conf, engine = ocr_crop(crop, field)
        fields.append(dict(
            field=field, text=text,
            det_conf=round(det_conf, 3), ocr_conf=round(ocr_conf, 3), engine=engine,
            cx=(x0 + x1) / 2 / W, cy=(y0 + y1) / 2 / H,
            x0=x0 / W, y0=y0 / H, x1=x1 / W, y1=y1 / H,
            bbox=[x0, y0, x1, y1],
        ))
    return fields, (W, H)


def annotate(image_bgr, fields):
    """Draw bounding boxes + labels on an RGB copy of the image."""
    im = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    colors = {"block": (255, 140, 0)}
    for d in fields:
        x0, y0, x1, y1 = d["bbox"]
        col = colors.get(d["field"], (255, 0, 0))
        cv2.rectangle(im, (x0, y0), (x1, y1), col, 2)
        cv2.putText(im, d["field"], (x0, max(0, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 0), 1)
    return im


# ============================================================
# CELL 10 — Structured JSON builder (block/proximity grouping, NO translation)
# ============================================================
def _num(t):
    m = re.search(r"\d+(?:[./]\d+)?", str(t))
    return m.group(0) if m else clean_text(t)


def grab_strength(t):
    m = re.search(r"\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|iu|%)", str(t).lower())
    return m.group(0).replace(" ", "") if m else clean_text(t)


def grab_duration(t):
    s = str(t).lower()
    m = (re.search(r"\d+\s?(?:days?|weeks?|months?)", s)
         or re.search(r"x\s?\d+", s)
         or re.search(r"\d+\s?/\s?(?:7|12|52)", s))
    return m.group(0).replace(" ", "") if m else ""


def split_dose_freq_dur(dose_text):
    """From a medicine_dose string, pull frequency code (1+1+1 / 1x3), duration, keep Urdu instructions."""
    t = clean_text(dose_text)
    freq = ""
    m = re.search(r"[0-3]\s*[\+xX\-]\s*[0-3](?:\s*[\+xX\-]\s*[0-3])?", t)
    if m:
        freq = m.group(0).replace(" ", "")
    dur = grab_duration(t)
    instr = t
    if freq:
        instr = instr.replace(m.group(0), "")
    if dur:
        instr = re.sub(re.escape(dur), "", instr, flags=re.I)
    instr = clean_text(instr)
    return freq, dur, instr


def group_medicines(fields):
    """Group medicine_* boxes by the 'block' that contains them; fallback to y-proximity."""
    blocks      = [d for d in fields if d["field"] == "block"]
    med_fields  = ("medicine_type", "medicine_name", "medicine_power", "medicine_dose")
    meds        = [d for d in fields if d["field"] in med_fields]

    def inside(d, b):
        return b["x0"] <= d["cx"] <= b["x1"] and b["y0"] <= d["cy"] <= b["y1"]

    groups = []
    if blocks:
        for b in sorted(blocks, key=lambda b: b["cy"]):
            mem = [d for d in meds if inside(d, b)]
            if mem:
                groups.append(mem)
        used     = {id(d) for g in groups for d in g}
        leftover = [d for d in meds if id(d) not in used]
        for d in leftover:
            if groups:
                g = min(groups, key=lambda gg: abs(np.mean([m["cy"] for m in gg]) - d["cy"]))
                g.append(d)
            else:
                groups.append([d])
    else:
        meds = sorted(meds, key=lambda d: d["cy"])
        cur  = []
        ref  = None
        for d in meds:
            if ref is None or abs(d["cy"] - ref) < 0.06:
                cur.append(d)
            else:
                groups.append(cur)
                cur = [d]
            ref = d["cy"]
        if cur:
            groups.append(cur)
    return groups


def build_structured(fields, img_size=None):
    def pick(name):
        v = [d for d in fields if d["field"] == name and d["text"]]
        v = sorted(v, key=lambda d: -d["ocr_conf"])
        return v[0]["text"] if v else ""

    # medicines
    medicines = []
    for g in group_medicines(fields):
        rec = {d["field"]: d["text"] for d in g}
        dose_raw = rec.get("medicine_dose", "")
        freq, dur, instr = split_dose_freq_dur(dose_raw)
        medicines.append({
            "medicine_type":  clean_text(rec.get("medicine_type", "")),
            "medicine_name":  clean_text(rec.get("medicine_name", "")),
            "medicine_power": grab_strength(rec.get("medicine_power", "")),
            "frequency":      freq,
            "duration":       dur,
            "instructions":   instr,
        })

    raw       = " | ".join(f"{d['field']}:{d['text']}" for d in fields if d["text"])
    full_lang = detect_lang(" ".join(d["text"] for d in fields))
    weak      = [d["field"] for d in fields if d["text"] and d["ocr_conf"] > 0 and d["ocr_conf"] < 0.4]

    warnings = [
        "This is an automated reading. Verify all medicines and doses with a qualified pharmacist/doctor before use."
    ]
    if weak:
        warnings.append("Low OCR confidence for: " + ", ".join(sorted(set(weak))) + " — please double-check.")

    return {
        "patient_info": {
            "name":   pick("name"),
            "age":    _num(pick("age")),
            "gender": clean_text(pick("gender")),
            "date":   clean_text(pick("date")),
        },
        "diagnosis": clean_text(pick("diagnosis")),
        "history":   clean_text(pick("history")),
        "vitals": {
            "bp":     clean_text(pick("bp")),
            "temp":   _num(pick("temp")),
            "weight": clean_text(pick("weight")),
        },
        "medicines":         medicines,
        "raw_ocr_text":      raw,
        "detected_language": full_lang,
        "warnings":          warnings,
    }


# ============================================================
# Public convenience: full inference on one image
# ============================================================
def run_pipeline(detector, image_bgr, conf_thres=0.25):
    """End-to-end: image_bgr -> (annotated_rgb, fields_list, structured_json)."""
    fields, wh = detect_fields(detector, image_bgr, conf_thres=conf_thres)
    structured = build_structured(fields, wh)
    annot      = annotate(image_bgr, fields)
    return annot, fields, structured


__all__ = [
    "CFG", "CANON_CLASSES", "CANON_ID", "CANON", "FIELD_PROMPT", "URDU_RANGE",
    "DEVICE",
    "clean_text", "detect_lang", "prep_crop",
    "_load_vlm", "_vlm_read", "_tess_read", "ocr_crop",
    "load_detector", "detect_fields", "annotate",
    "_num", "grab_strength", "grab_duration", "split_dose_freq_dur",
    "group_medicines", "build_structured", "run_pipeline",
]
