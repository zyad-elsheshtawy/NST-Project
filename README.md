<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:4f46e5,100:10b981&height=210&section=header&text=NST%20Studio%20-%20Pro&fontSize=50&fontColor=f8fafc&animation=fadeIn&fontAlignY=38&desc=Neural%20Style%20Transfer%20using%20Self-Attentional%20Networks%20(SANet)&descAlignY=62&descSize=18" width="100%" alt="NST Studio - Pro Banner" />

<br/>

[![Author](https://img.shields.io/badge/Author-Zyad%20Elsheshtawy-6366f1?style=for-the-badge&logo=github&logoColor=white)](https://github.com/zyad-elsheshtawy)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-REST%20API-10b981?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Web UI](https://img.shields.io/badge/Frontend-NST%20Studio%20Pro-0f172a?style=for-the-badge&logo=html5&logoColor=6366f1)](#-frontend-studio--features)

<p align="center">
  <strong>🎨 Transform ordinary photos into fine-art masterpieces in real time using Self-Attentional Style Transfer (SANet), wrapped in a sleek dark-mode Web Studio with interactive Before/After comparison and perceptual quality analytics.</strong>
</p>

[✨ Showcase](#-visual-showcase) •
[🚀 Features](#-frontend-studio--features) •
[🧠 Architecture](#-model-architecture) •
[🛠️ Quick Start](#️-quick-start) •
[📡 API Endpoints](#-flask-api-endpoints) •
[📊 Metrics](#-evaluation-metrics) •
[👤 Author](#-author)

</div>

---

## ✨ Visual Showcase

Real results generated directly by the **SANet** model included in [`DL_Project/outputs/`](DL_Project/outputs):

<div align="center">

| 🖼️ Content Image | 🎨 Style Reference | ✨ Stylized Output |
| :---: | :---: | :---: |
| <img src="DL_Project/input/chicago.jpg" width="240" alt="Chicago Content"/><br/><sub>`chicago.jpg`</sub> | <img src="DL_Project/style/Starry.jpg" width="240" alt="Starry Night Style"/><br/><sub>`Starry.jpg`</sub> | <img src="DL_Project/outputs/chicago_stylized_Starry.jpg" width="240" alt="Chicago Starry Output"/><br/><sub>`chicago_stylized_Starry.jpg`</sub> |
| <img src="DL_Project/input/chicago.jpg" width="240" alt="Chicago Content"/><br/><sub>`chicago.jpg`</sub> | <img src="DL_Project/style/wave.jpg" width="240" alt="The Great Wave Style"/><br/><sub>`wave.jpg`</sub> | <img src="DL_Project/outputs/chicago_stylized_wave.jpg" width="240" alt="Chicago Wave Output"/><br/><sub>`chicago_stylized_wave.jpg`</sub> |
| <img src="DL_Project/input/Content.jpg" width="240" alt="Content Photo"/><br/><sub>`Content.jpg`</sub> | <img src="DL_Project/style/candy.jpg" width="240" alt="Candy Style"/><br/><sub>`candy.jpg`</sub> | <img src="DL_Project/outputs/Content_stylized_candy.jpg" width="240" alt="Content Candy Output"/><br/><sub>`Content_stylized_candy.jpg`</sub> |
| <img src="DL_Project/input/chicago.jpg" width="240" alt="Chicago Content"/><br/><sub>`chicago.jpg`</sub> | <img src="DL_Project/style/la_muse.jpg" width="240" alt="La Muse Style"/><br/><sub>`la_muse.jpg`</sub> | <img src="DL_Project/outputs/chicago_stylized_la_muse.jpg" width="240" alt="Chicago La Muse Output"/><br/><sub>`chicago_stylized_la_muse.jpg`</sub> |

</div>

---

## 🚀 Frontend Studio & Features

Built with a modern **Dark Slate & Indigo** interface ([`DL_Project/index.html`](DL_Project/index.html)) powered by a **Flask** backend ([`DL_Project/app.py`](DL_Project/app.py)):

<table>
<tr>
<td width="50%" valign="top">

### 🎨 **Stylize Workspace**
- **Drag & Drop Upload Zones** for instant Content & Style image selection with live previews.
- **Style Strength Slider (`alpha`)** from `0.0` to `1.0` for smooth blending between original content and stylized output.
- **Resolution Selector**: `256px` *(Fast Demo)* or `512px` *(High Quality)*.
- **Preserve Color Mode (YUV)** keeps the original content's color palette (`U, V`) while transferring artistic texture & luminance (`Y`).
- **One-Click Artwork Download** right from the output card.

</td>
<td width="50%" valign="top">

### 📊 **Evaluation Dashboard**
- **Interactive Before / After Split Slider** to compare the Original vs. Stylized image side-by-side in real time.
- **Live Perceptual Quality Metrics** calculated via [`Evaluation_metrics.py`](DL_Project/Evaluation_metrics.py):
  - **PSNR** *(Peak Signal-to-Noise Ratio)*
  - **SSIM** *(Structural Similarity Index)*
  - **LPIPS** *(Learned Perceptual Image Patch Similarity — AlexNet)*
- **Interactive Tooltips** explaining target ranges and metric interpretation.

</td>
</tr>
</table>

---

## 🧠 Model Architecture

The inference engine ([`DL_Project/eval_clean.py`](DL_Project/eval_clean.py)) implements **Style-Attentional Networks (SANet)** with multi-scale VGG-19 feature fusion (`relu4_1` and `relu5_1`):

```mermaid
flowchart LR
    C["🖼️ Content Image"] --> E["VGG-19 Encoder<br/>(enc_1 → enc_5)"]
    S["🎨 Style Image"] --> E
    E -->|"C4, S4"| SA4["SANet 4_1<br/>(Mean-Var Norm + Softmax Attention)"]
    E -->|"C5, S5"| SA5["SANet 5_1<br/>(Mean-Var Norm + Softmax Attention)"]
    SA5 --> UP["Upsample 2×"]
    SA4 --> ADD(("+"))
    UP --> ADD
    ADD --> CONV["Merge Conv 3×3"]
    CONV --> DEC["CNN Decoder<br/>(decoder.pth)"]
    DEC --> POST{"Post-Processing<br/>Alpha Blend & YUV Color"}
    POST --> OUT["✨ Stylized Artwork"]
```

<details>
<summary><strong>🔍 Deep-Dive: Included Pre-trained Weights & Training Datasets</strong></summary>

- **Pre-trained Weights (included in repo):**
  - [`vgg_normalised.pth`](DL_Project/vgg_normalised.pth) — Normalized VGG-19 feature extractor (`~76.4 MB`)
  - [`transformer.pth`](DL_Project/transformer.pth) — Trained dual-scale SANet Transformer module (`~17.0 MB`)
  - [`decoder.pth`](DL_Project/decoder.pth) — Trained symmetric image reconstruction Decoder (`~13.4 MB`)
- **Training Pipeline ([`Train.ipynb`](DL_Project/Train.ipynb)):**
  - **Content Dataset:** MS COCO `train2014`
  - **Style Dataset:** Painter By Numbers (`painter-by-numbers-resized`)
  - Automatic GPU/CPU execution (`cuda` if available, seamless fallback to `cpu`).

</details>

---

## 📁 Project Structure

```text
NST-Project/
├── README.md
├── .gitignore
└── DL_Project/
    ├── app.py                   # Flask server & REST API endpoints
    ├── eval_clean.py            # VGG-19 + SANet + Decoder inference & YUV color preservation
    ├── Evaluation_metrics.py    # PSNR, SSIM, and LPIPS evaluation metrics
    ├── index.html               # NST Studio - Pro interactive dark-theme Web UI
    ├── Train.ipynb              # Colab training notebook (COCO + Painter by Numbers)
    ├── vgg_normalised.pth       # Pre-trained VGG-19 encoder weights
    ├── transformer.pth          # Trained SANet transformer weights
    ├── decoder.pth              # Trained decoder weights
    ├── input/                   # Sample content images
    ├── style/                   # Sample artistic style references
    ├── output/ & outputs/       # Pre-generated stylized sample outputs
    └── uploads/                 # Runtime upload workspace
```

---

## 🛠️ Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/zyad-elsheshtawy/NST-Project.git
cd NST-Project/DL_Project
```

### 2. Install Dependencies
```bash
pip install flask werkzeug torch torchvision pillow lpips scikit-image numpy
```

### 3. Run NST Studio - Pro
```bash
python app.py
```
Then open your browser at **`http://127.0.0.1:5000`** — upload a content image and a style image, tune the sliders, and click **Generate**!

---

## 📡 Flask API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the **NST Studio - Pro** Web UI (`index.html`). |
| `POST` | `/upload` | Multipart upload (`content_image`, `style_image`) saved to `uploads/`. |
| `POST` | `/stylize` | JSON body (`content_path`, `style_path`, `alpha`, `image_size`, `preserve_color`) → generates stylized artwork in `outputs/`. |
| `POST` | `/evaluate` | JSON body (`content_path`, `stylized_path`) → returns `PSNR`, `SSIM`, and `LPIPS` scores. |
| `GET` | `/outputs/<filename>` | Serves generated stylized images. |

---

## 📊 Evaluation Metrics

[`Evaluation_metrics.py`](DL_Project/Evaluation_metrics.py) evaluates stylized outputs at `256×256` RGB against the original content image:

| Metric | Full Name | Interpretation |
| :--- | :--- | :--- |
| **PSNR** | Peak Signal-to-Noise Ratio | Higher values indicate less distortion / noise (`10–25 dB` typical in stylization). |
| **SSIM** | Structural Similarity Index | Measures structural preservation (`0.2 – 0.5` target range for artistic balance). |
| **LPIPS** | Learned Perceptual Image Patch Similarity | AlexNet-based perceptual distance (**lower is better**). |

---

## 👤 Author

<div align="center">

### **Zyad Elsheshtawy | زياد الششتاوي**

[![GitHub](https://img.shields.io/badge/GitHub-zyad--elsheshtawy-181717?style=for-the-badge&logo=github)](https://github.com/zyad-elsheshtawy)

<sub>Developed & maintained by <strong>Zyad Elsheshtawy</strong> • 2026</sub>

<br/>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:10b981,50:4f46e5,100:0f172a&height=110&section=footer" width="100%" alt="Footer Wave" />

</div>
