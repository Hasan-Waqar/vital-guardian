<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&amp;color=0%3ACB2D3E%2C100%3AEF473A&amp;height=200&amp;section=header&amp;fontColor=ffffff&amp;animation=fadeIn&amp;text=Vital%20Guardian&amp;fontSize=42&amp;fontAlignY=36&amp;desc=Multimodal%20ICU%20patient%20monitoring%20%C2%B7%20vision%20%2B%20audio%20%2B%20LLM&amp;descSize=17&amp;descAlignY=58" alt="Vital Guardian"/>

<img src="https://img.shields.io/badge/Accuracy-97.2%25-2ea44f?style=for-the-badge" alt="Accuracy: 97.2%"/> <img src="https://img.shields.io/badge/False%20alarms-1.8%25-1f6feb?style=for-the-badge" alt="False alarms: 1.8%"/> <img src="https://img.shields.io/badge/Alert%20latency-1.31%20s-8957e5?style=for-the-badge" alt="Alert latency: 1.31 s"/>

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python"/> <img src="https://img.shields.io/badge/OpenVINO-0071C5?style=flat-square&amp;logo=intel&amp;logoColor=white" alt="OpenVINO"/> <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&amp;logo=tensorflow&amp;logoColor=white" alt="TensorFlow"/> <img src="https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square" alt="MediaPipe"/> <img src="https://img.shields.io/badge/Whisper-412991?style=flat-square&amp;logo=openai&amp;logoColor=white" alt="Whisper"/> <img src="https://img.shields.io/badge/Gemini-8E75B2?style=flat-square&amp;logo=googlegemini&amp;logoColor=white" alt="Gemini"/> <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&amp;logo=fastapi&amp;logoColor=white" alt="FastAPI"/> <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&amp;logo=postgresql&amp;logoColor=white" alt="PostgreSQL"/> <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&amp;logo=docker&amp;logoColor=white" alt="Docker"/>

</div>

---
**Final year project at FAST-NUCES Islamabad**, built as a three-person team with Mahad Khan.

> **My role:** I owned the **Auditory Watchdog**, the system's audio module, from design through deployment. I also contributed to the vision pipeline and the Gemini verification layer, and moved model inference off the remote Kaggle endpoint onto a local GPU, so the vision and audio models run fully offline on the machine itself.

Vital Guardian watches and listens to ICU patients who can't call for help. It
detects **falls, seizures and audible distress**, verifies each candidate alert with
an LLM, and sends a short clinical report to the nurses' dashboard. All raw video and
audio is processed on the device. Only structured event data (JSON) ever leaves it.

## 📊 Results

Evaluated on public and simulated data, not a clinical trial.

**Full system** (150 scenarios: 75 emergencies, 75 benign):

| Configuration | Accuracy | Recall | Precision | False-alarm rate |
|---|---|---|---|---|
| Vision only (MoViNet + MediaPipe) | 88.0% | 88.5% | 74.2% | 11.3% |
| + Auditory Watchdog | 92.7% | 91.8% | 82.6% | 6.0% |
| + Gemini verification (Tier-2) | 95.3% | 91.5% | 91.0% | 3.1% |
| **Final system (+ Tier-3 enrichment)** | **97.2%** | **92.0%** | **94.8%** | **1.8%** |

Each module pays for itself: adding audio halves the false alarms, and the LLM layer
cuts them from 6.0% to 1.8%. Mean end-to-end alert latency is **1.31 s** (p95 1.70 s),
under the 2-second requirement.

**Individual classifiers** (held-out test sets):

| Model | Test set | Recall | Precision | F1 |
|---|---|---|---|---|
| MoViNet-A2 fall detector | 583 videos | 84.9% | 80.2% | 0.828 |
| MoViNet-A2 seizure detector | 84 videos | 88.0% | 69.8% | 0.778 |
| YAMNet distress classifier | 200 clips | 90.2% | 87.6% | 0.889 |

Recall is deliberately prioritised over precision: in an ICU, a missed fall is worse
than a false alarm, and the LLM layer filters the false alarms out afterwards.

## ⚙️ How it works

```
 Camera ─► Visual Guardian ─┐
                            ├─► Cognitive Core ─► Nurse dashboard
 Mic ────► Auditory Watchdog┘    (Gemini, JSON only)  (FastAPI + WebSocket)
```

**Visual Guardian** (`visual_guardian/`)
- YOLOv11n person detection, exported to Intel OpenVINO for fast CPU inference
- MoViNet-A2 video classifiers for falls (16-frame clips) and seizures (64 frames)
- A MediaPipe pose "kinematic safety net" that suppresses false positives from normal
  repositioning

**Auditory Watchdog** (`auditory_watchdog/`), *my module*
- YAMNet sound classification mapped to a 4-tier clinical severity scale
  (coughing, thuds, crying, moaning)
- Faster-Whisper (INT8, CPU) speech recognition with automatic **English/Urdu** detection,
  primed with distress vocabulary (help, nurse, madad, dard), so a phrase like
  *"nurse, mujhe dard ho raha hai"* reaches the Cognitive Core as text
- Silero VAD **privacy shield**: drops silence instantly and switches to "visitor mode",
  pausing transcription during conversations
- Fully offline: no audio leaves the device

**Cognitive Core** (`cognitive_core/`)
- **Tier-2:** Gemini confirms or suppresses each candidate alert, based on structured
  event JSON only
- **Tier-3:** Gemini writes a short clinical narrative that nurses can act on
- **Reflex engine:** a deterministic scorer that raises a preliminary alert in under 50 ms,
  with no API call, while Gemini is still verifying

**Dashboard** (`scripts/demo/`): FastAPI and WebSocket backend, PostgreSQL storage,
and nurse and admin views with alert history.

## 🚀 Run it

```bash
cp .env.example .env          # add your own GEMINI_API_KEY
docker compose up -d db
docker compose up -d app      # dashboard on http://localhost:8000
```

Or run it locally: `pip install -r requirements.txt`, then `python scripts/demo/demo_server.py`.
See [docs/QUICK_START.md](docs/QUICK_START.md) and
[technical_documentation.md](technical_documentation.md) for details, including the
Kaggle GPU inference mode.

The demo database seeds **fictional** staff accounts with simple passwords. Change
them before running anywhere other than your own machine.

## 📁 Repository layout

| Path | What's inside |
|---|---|
| `visual_guardian/` | Person detector, tracker, temporal encoders, fall and seizure classifiers |
| `auditory_watchdog/` | Audio capture, privacy shield, distress classifier, keyword spotter |
| `cognitive_core/` | Reflex engine, Gemini verifier, reasoning engine |
| `scripts/demo/` | FastAPI server, WebSocket orchestration, DB models, dashboard UI |
| `notebooks/` | Kaggle training notebooks (fall, seizure, k-fold) |
| `report/` | LaTeX chapters of the project report |
| `docs/` | Architecture notes, training guides, analysis |

---

<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&amp;color=0%3ACB2D3E%2C100%3AEF473A&amp;height=110&amp;section=footer&amp;fontColor=ffffff&amp;animation=fadeIn" alt="footer"/>

</div>
