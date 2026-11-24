# PHASE 0 AUDIT REPORT: VIETNAMESE CAR ALPR SYSTEM

> **Document Type:** Production Engineering Audit & Baseline Verification  
> **Date:** 2026-11-10  
> **Auditor:** Senior Computer Vision & ML Systems Engineer  
> **Status:** AUDIT COMPLETE — PENDING USER APPROVAL FOR PHASE 1  

---

## 1. Scope & System Status

- **Project Root:** `E:\LicensePlateAI`
- **Data References:** `E:\vietnamese-license-plate-recognition\VNLP` & `E:\LicensePlateAI\dataset`
- **Scope Restriction:** Vietnamese Car / Commercial Vehicle License Plates (Car Long & Car Square). Motorcycles excluded.
- **Git Status:** `E:\LicensePlateAI` is currently **NOT a Git repository** (`fatal: not a git repository`). Initializing a versioned repository or recoverable checkpoint is critical before any modification.

---

## 2. Environment & Hardware Audit

| Component | Verified Specification | Engineering Assessment |
|---|---|---|
| **OS** | Windows 11 Pro 64-bit | Compatible |
| **System RAM** | 32 GB (Total: 33,250,744 KB, Free: ~9.78 GB) | Sufficient for batch loading & caching |
| **GPU Hardware** | **NVIDIA GeForce RTX 3050 Laptop GPU** | Dedicated GPU present |
| **GPU VRAM** | **4,096 MiB (4.0 GB)** | ⚠️ **Severe constraint**: High risk of CUDA OOM if batch size $\ge 8$ at imgsz=640 |
| **Driver / CUDA System** | Driver: 610.78, CUDA Driver: 13.3 | System driver supports modern CUDA |
| **PyTorch in `.venv`** | `torch==2.14.1+cpu` (`CUDA available: False`) | ⚠️ **Critical finding**: PyTorch is currently CPU-only. GPU acceleration is inactive |
| **Ultralytics** | `8.4.208` | Installed |
| **PaddlePaddle / PaddleOCR**| `paddlepaddle==2.6.2` (CPU build) | Installed |
| **OpenCV** | `4.11.0` | Installed |
| **ONNX / TensorRT** | `onnx`: NOT INSTALLED, `tensorrt`: NOT INSTALLED | ⚠️ Needs installation before Phase 5 deployment |

---

## 3. Dataset Audit (Car ALPR Specifics)

### 3.1 `E:\LicensePlateAI\dataset`
- **Structure:** YOLO format single-class (`0: license_plated`).
- **Counts:**
  - `images/train`: 25,332 images (`labels/train`: 25,332 txt files)
  - `images/val`: 3,136 images (`labels/val`: 3,136 txt files)
  - `images/test`: 3,211 images (`labels/test`: 3,211 txt files)
  - **Total Images & Annotations:** **31,679**
- **Annotation Integrity:**
  - Invalid bounding boxes ($<0$ or $>1$): **0**
  - Empty annotation files: **0**
  - Multi-plate images: **0** (all single plate per image)
  - Resolution: 100% $640 \times 480$
- **Origin & Leakage:**
  - Matches the cleaned Car-only subset from `alpr-project/reports/DATA_REPORT.md` (19,061 `one_row` + 12,618 `two_rows` = 31,679 images).
  - Generated using **Group Split by Unique Plate ID** $\rightarrow$ **0.00% plate identity leakage**.

### 3.2 Configuration Bug Identified
- `E:\LicensePlateAI\dataset\data.yaml` has a hardcoded foreign path:
  `path: C:/Users/rmsra/PycharmProjects/LicensePlateAI/dataset`
  This must be normalized to relative or actual path in Phase 1.

---

## 4. Baseline Verification & Discrepancy Analysis

| Metric | Historical Claim | Verified Actual Measurement | Source / Evidence |
|---|---:|---:|---|
| **Detection Precision** | *Unstated* | **99.96%** (0.99965) | `runs/detect/runs/yolov8s/results.csv` (epoch 100, 3136 val imgs) |
| **Detection Recall** | ~99.4% | **99.97%** (0.99968) | `runs/detect/runs/yolov8s/results.csv` (epoch 100, 3136 val imgs) |
| **Detection mAP50** | 99.48% | **99.48%** (0.99483) | `runs/detect/runs/yolov8s/results.csv` (epoch 100, 3136 val imgs) |
| **Detection mAP50-95**| 80.59% | **80.59%** (0.80592) | `runs/detect/runs/yolov8s/results.csv` (epoch 100, 3136 val imgs) |
| **Exact Match Accuracy**| ~83.3% | **83.33%** (10/12 exact) | ⚠️ **Severe limitation**: Evaluated on only **12 labeled test car images** (`runs/example_report/evaluation_report.md`) |
| **Character Error Rate**| ~5.2% | **14.29%** (CER 0.1429) | ⚠️ **Discrepancy**: Claimed 5.2% was inaccurate. Actual measured CER is 14.29% |
| **End-to-End Latency** | ~45 ms/image | **391.89 ms/image** (CPU) | ⚠️ **Discrepancy**: Claimed 45 ms was unsupported. Measured CPU latency is ~392 ms (YOLO: 272.6 ms, OCR: 115.6 ms) |

---

## 5. Critical Technical Inaccuracies & Risks in Roadmap

1. **VRAM vs. Batch Size Fallacy**:
   - The roadmap recommended training with `batch=16` or `batch=32`. The actual GPU has **only 4GB VRAM**. Running YOLOv8s/YOLOv11s at `imgsz=640` with `batch=16` will trigger immediate CUDA Out Of Memory. Maximum safe batch size on 4GB VRAM is `batch=4` or `batch=8` with gradient accumulation.
2. **Evaluation Sample Size Fallacy**:
   - The reported baseline Exact Match Accuracy of 83.3% was derived from **12 test images**, which has zero statistical significance. A proper test evaluation must run across all **3,211 test images** in `dataset/images/test`.
3. **PyTorch CPU Execution**:
   - The existing `.venv` has PyTorch CPU installed (`torch.cuda.is_available() == False`). Running training or 18ms inference targets is impossible without a CUDA-enabled PyTorch build.
4. **Single-Class vs. Two-Class Distinction**:
   - The dataset currently lumps all plates into class `0: license_plated`. However, single-row rectangular plates ($520 \times 110\text{ mm}$) and double-row square plates ($330 \times 165\text{ mm}$) require completely different OCR rectification and line segmentation strategies.

---

## 6. Audit Sign-off
- Baseline limitations documented.
- Hardware boundaries verified.
- Dataset source traceable.
- Ready for Phase 1 upon user confirmation.
