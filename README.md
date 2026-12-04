# PhishGuard: Multi-Modal Phishing & Synthetic Media Detection

PhishGuard is a browser extension and Flask backend for inspecting web pages, embedded audio/video streams, and images for phishing and synthetic media indicators. It combines lexical URL analysis, NLP text classification, DOM layout inspection, live acoustic forensics, computer-vision frame analysis, and standalone image forensics into a single risk assessment.

## Key Capabilities

- **Five-Modality Page Inspection (`/analyze`)**: Evaluates URL structure, visible page text, DOM visual layout, audio/vishing signals, and video/deepfake signals, then correlates 64-D embeddings in `phishfusion.py`.
- **Standalone Image Forensics (`/analyze_image_file`)**: Inspects uploaded, pasted (`Ctrl+V`), or right-clicked images using Error Level Analysis (ELA) heatmaps, 2D-FFT spectral checks, Laplacian edge disparity, and PRNU noise analysis via `image_forensics.py`.
- **Live Media Stream Forensics**: Captures active HTML5 video player frames and WebM audio snippets during playback via `extension/content.js` and `extension/background.js`, running `test_video.py` and `audio_forensics.py` (with `imageio-ffmpeg` fallback for environments without system `ffmpeg`).
- **Dual-Mode Backend & Custom Domain**: Supports **Auto** (Local with Cloud failover), **Local** (`http://127.0.0.1:5000`), **Cloud**, and custom HTTPS backend URLs configured directly in the popup.
- **Explainability & History**: Displays per-modality scores, cross-modal correlation multipliers, SHAP-style feature impacts, detected indicator lists, and the last 50 local scan records.
- **Privacy & Terms Included**: Ships built-in `extension/privacy.html` and `extension/terms.html` pages linked from the extension footer.

## Analysis Modules

1. **URL Structure (`server.py`, `models/url_model/`)**
   - Extracts 63 lexical and host-based features (with feature selection and PCA) to detect suspicious TLDs, obfuscation, and brand impersonation.
2. **Text / NLP (`server.py`, `models/text_model/`)**
   - Uses a 15,000-token TF-IDF vectorizer and classifier combined with domain context and urgency/credential-harvesting checks.
3. **Visual Layout (`server.py`, `models/visual_model/`)**
   - Evaluates 16 DOM and layout features (password inputs, login forms, external image ratios, favicon origin mismatches, hidden elements, overlays).
4. **Audio / Vishing (`audio_forensics.py`, `server.py`, `models/audio_model/`)**
   - Decodes uploaded or live WebM/MP3/WAV audio (via system `ffmpeg` or `imageio-ffmpeg`) to measure pitch (F0), jitter, shimmer, spectral flatness, and vocoder artifacts, falling back to 12-D DOM/vishing features when no audio stream is present.
5. **Video / Deepfake (`test_video.py`, `server.py`, `models/video_model/`)**
   - Analyzes sampled video frames for sharpness fluctuation (CV), localized facial vs. background warping ratios, and 2D-FFT high-frequency noise deficits, falling back to 8-D page/DOM metadata features when no frames are captured.
6. **Image Forensics (`image_forensics.py`, `test_image.py`)**
   - Computes multi-quality ELA statistics and heatmaps, 2D-FFT spectra, edge gradients, noise consistency, and EXIF/metadata checks.

## Architecture

### Browser Extension (`extension/`)
- **Manifest V3** (`extension/manifest.json`) with `background.js` service worker, `content.js` media monitor and in-page inspection toast, and `popup.html` / `popup.css` / `popup.js`.
- Popup opens on the **Analysis** tab by default, with tabs for **History**, **Test Cases**, and **Image**, plus a **Domain** drawer for connecting a custom HTTPS backend.

### Backend API (`server.py`)
- Built with **Flask**, **Gunicorn** (`Procfile`), **Scikit-Learn**, **NumPy**, **SciPy**, **Pillow**, and **imageio-ffmpeg**.
- Main endpoints:
  - `GET /health` - server and loaded model status
  - `POST /analyze` - multi-modal webpage, audio, and video inspection
  - `POST /analyze_image_file` - standalone image forensics and ELA heatmap
  - `POST /analyze_audio_file` - standalone audio file forensics
  - `GET /history` - recent server-side scan log
  - `GET /demo` - sample threat payload
  - `POST /train` and `GET /train/status` - model training trigger and status

## Installation & Usage

### 1. Load the Chrome Extension
1. Open Chrome and go to `chrome://extensions/`.
2. Enable **Developer mode**.
3. Click **Load unpacked** and select the `extension/` folder.
4. By default, **Auto** mode connects to `http://127.0.0.1:5000` if running locally and fails over to the configured cloud endpoint (or your custom domain via the **Domain** button).

### 2. Run the Local Backend (Optional)
```bash
pip install -r requirements.txt
python server.py
```
CLI tools are also available for local file inspection:
```bash
python test_video.py "path/to/video.mp4"
python test_audio.py "path/to/audio.mp3"
python test_image.py "path/to/image.png"
```

### 3. Cloud Deployment (Render)
- Build command: `pip install -r requirements_server.txt`
- Start command (from `Procfile`): `gunicorn server:app --timeout 120 --workers 1 --threads 4`
- Environment variable: `PYTHONUTF8=1`

## Technology Stack
- **Backend**: Python 3.10+, Flask, Gunicorn, Scikit-Learn, NumPy, SciPy, Joblib, Pandas, Pillow, imageio-ffmpeg
- **Extension**: Chrome Manifest V3, JavaScript (ES6), HTML5, CSS3
