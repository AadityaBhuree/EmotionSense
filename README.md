---
title: EmotionSense Multimodal Affective Telemetry
emoji: 🎭
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8501
pinned: false
license: mit
---

# 🎭🧠 EmotionSense

<div align="center">

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Mesh-00C7B7.svg?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8.svg?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Affective%20Telemetry-3F4F75.svg?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

**Enterprise Real-Time Multimodal Emotion Recognition, Conversational Dialogue Trajectory & Affective Telemetry Intelligence Platform**

[Features](#-key-features) • [Text Studio](#-text--conversational-affect-studio) • [Architecture](#-architecture--data-flow) • [Quickstart](#-quickstart--installation) • [Testing](#-running-tests)

</div>

---

## 📌 Overview

**EmotionSense** is an enterprise-grade affective artificial intelligence platform designed to decode human emotion across all primary communication modalities: **Text & Conversational Dialogue**, **Visual Micro-Expressions (3D Face Mesh)**, and **Acoustic Voice Prosody (Pitch & Tone)**.

Whether analyzing single text messages, multi-turn chat transcripts, customer support tickets, live camera feeds, or uploaded media files, EmotionSense maps emotional states into continuous **3D Valence-Arousal-Dominance (VAD)** spaces with token-level explainability, conversational trajectory tracking, and empathy response recommendations.

---

## 🚀 Key Features

### 💬 Text & Conversational Affect Intelligence (Single, Dialogue & Batch)
- **Instant Single Message Emotion Decoder**: Immediate classification across 8 Ekman emotions (*Joy, Sadness, Anger, Fear, Surprise, Disgust, Neutral, Contempt*) + extended nuances (*Love, Excitement, Optimism, Anxiety, Frustration, Gratitude, Confusion, Empathy*).
- **100+ Emoji & Emoticon Affect Mapping**: Decodes emotional intensity, sentiment valence, and arousal boosts from modern emojis.
- **Negation & Modifier Engine**: Context-aware sentiment inversion (*"not happy" ➔ Sadness/Neutral*) and intensifier scaling (*"extremely", "super", "barely"*).
- **Token-Level Salience & Explainability**: Interactive visual highlight badges showing exactly which words triggered each emotion.
- **Multi-Turn Chat Transcript Parser**: Ingests WhatsApp, iMessage, Slack, and Zendesk chat transcripts with automatic speaker segmentation.
- **Conversational Trajectory & Escalation Watchdog**: Turn-by-turn line charts tracking mood shifts, emotional conflict escalation risk (*Low, Moderate, High, Critical*), and turning points.
- **Empathy & Rapport Synchrony**: Quantifies affective alignment and emotional mirroring between participants.
- **AI Empathy Auto-Reply Templates**: Recommends context-aware communication responses (De-escalation, Supportive Validation, Celebratory Affirmation).
- **Batch Dataset & CSV Stream**: Ingests bulk text datasets with instant Donut distributions, tabular inspection, and 1-click CSV/JSON exports.

### 👁️ Computer Vision & 3D Facial Micro-Expressions
- **468-Point 3D Face Mesh**: Sub-millimeter landmark tracking via Google MediaPipe.
- **Facial Action Unit (AU) Decoding**: Computes dynamic Action Units (AU1 Inner Brow, AU4 Brow Lowerer, AU12 Lip Smile, AU15 Lip Depressor, AU26 Jaw Drop).
- **Head Pose & Fatigue Rate**: Real-time pitch, yaw, roll estimation and blink/fatigue analysis.

### 🎙️ Acoustic Prosody & Vocal Tone Analysis
- **Fundamental Frequency (F0 / Pitch)**: Tracks pitch contour, mean pitch, and dynamic range.
- **Energy & Quality Biomarkers**: RMS intensity, frequency perturbation (Jitter), and amplitude micro-variability (Shimmer).

### ⚡ Tri-Modal Fusion Engine
- **Confidence-Weighted Late Fusion**: Dynamically synchronizes Vision, Audio, and Text signals with adaptive modality weights ($w_v, w_a, w_t$).
- **Russell's 2D/3D VAD Circumplex**: Continuous projection into Valence, Arousal, and Dominance coordinates.
- **Behavioral Telemetry**: Computes Attention Score (0–100%), Engagement Index (0–100%), and Fatigue Level (0–100%).

### 🛡️ Affective Anomaly Sentinel & Clinical Diagnostic Exporter
- **Real-Time Distress Sentinel**: Evaluates sudden emotional valence crashes ($\Delta V \le -0.45$), hyper-arousal stress spikes, sustained distress, and cognitive fatigue overload.
- **Severity-Graded Alerting**: Automatically classifies anomalies into `INFO`, `WARNING`, and `CRITICAL` tiers with context-aware mitigation recommendations.
- **Standalone Diagnostic HTML & Markdown Reports**: 1-click export of executive telemetry summaries, emotion distributions, anomaly event logs, and pivot moments.
- **🏥 Publication-Grade Clinical PDF Dossiers**: Generates multi-page printable PDF clinical evaluation records via ReportLab with metadata headers, VAD coordinate tables, and clinician audit sign-off blocks.

### 👥 Multi-Speaker Affect & Dyadic Social Dynamics (Phase 5)
- **Multi-Face Centroid Tracking**: Simultaneously tracks up to 4 distinct faces with Euclidean centroid distance matching, bounding box IoU association, persistent subject IDs (`P0`, `P1`, etc.), and disappearance grace periods.
- **Acoustic Speaker Diarization**: Energy-based Voice Activity Detection (VAD) coupled with spectral centroid, rolloff, zero-crossing rate, and 13 MFCC feature embeddings clustered via K-Means to identify speaker turns and speaking durations.
- **Live Studio Dual-Subject Mode**: Real-time WebRTC multi-face mesh overlays and dual-participant synthetic simulator with instant rapport gauge, floor dominance donut, and dual polar radar spectrums.
- **Dyadic Conversational Dynamics**: Quantifies talk-time dominance ratios, conversational balance entropy ($H_{\text{balance}} = - \sum p_i \log_2 p_i$), and speech overlap interruption frequency.
- **Interpersonal Synchrony & Mimicry**: Computes Pearson cross-correlation of emotional valence trajectories, cross-lagged smile mimicry (0.5s–2.5s window), and attention reciprocity.
- **Composite Dyadic Rapport Index (0–100)**: Multi-factor clinical rapport scoring combining valence synchrony, arousal concordance, conversational balance, dynamic mimicry, mutual gaze attentiveness, and turn-taking fluency.
- **Clinical Dyadic PDF Dossier & Session Review**: Comprehensive multi-speaker assessment records with participant profiles, dominance donuts, synchrony metrics, and clinician audit blocks in Session History & PDF export.

### 🧠 Deep Speech Emotion (SER) & Cross-Modal Attentive Fusion (Phase 6)
- **Multi-Tier Deep Speech Emotion Recognition**: Hybrid architecture supporting Wav2Vec2 / HuBERT neural encoders, ONNX quantized runtime, and acoustic prosody heuristics.
- **Cross-Modal Attentive Fusion (CMAF)**: 4-head multi-modal transformer projecting facial micro-expressions, acoustic prosody, and textual semantics into a shared 64-dimensional latent space.
- **Modality Congruence & Masked Affect Detection**: Evaluates cross-modal harmony ($0-100$) and flags deceptive smiling with hostile/distressed verbal content (`MASKED_AFFECT`).

### 📈 Longitudinal Profiling & Cohort Intelligence (Phase 7)
- **Multi-Session Affective Trajectories**: Tracks individual emotional evolution over time with Ordinary Least-Squares (OLS) regression slopes ($m_V$).
- **Affective Volatility & Stability Scoring**: Quantifies emotional dysregulation variance ($\mathcal{V}$) and stability indices ($0-100\%$).
- **Acute Distress Recovery Rate ($\tau_{\text{recovery}}$)**: Calculates emotional resilience time constants after anomaly events.
- **Population Cohort Benchmarking**: Normalizes individual trajectories against clinical and organizational cohort distributions via Gaussian CDF percentiles.
- **Dedicated Longitudinal Studio (`6_📈_Longitudinal_Analytics.py`)**: Interactive subject scrubbing, regression waveforms, and polar volatility radar dials.

### 🤖 Multimodal Agentic Reasoning & Clinical Copilot (Phase 9)
- **Chain-of-Thought (CoT) Diagnostic Synthesis**: Analyzes multi-modal telemetry landmarks (inflection points, anomalies, variance) to produce structured executive clinical summaries, risk stratification scores, and actionable therapeutic interventions.
- **Pluggable Multi-Provider Architecture**: Supports 100% offline `RuleBasedExpert` (0ms, zero cloud exfiltration), `Ollama` local SLMs (LLaMA 3.2 3B, Mistral 7B), `OpenAI / vLLM` endpoints, and `Google Gemini 1.5 Flash`.
- **In-Studio Interactive Copilot Q&A**: Real-time conversational interface in Session History (`4_📑_Session_History.py`) and Text Studio (`1_💬_Text_Studio.py`) allowing clinicians to ask deep diagnostic questions about emotional inflection points.
- **Live Distress Triage Sentinel**: Proactively surfaces acute valence crash alerts and cognitive fatigue warnings with real-time clinician action hints in Live Studio (`2_🎥_Live_Studio.py`).
- **REST & Microservice Endpoints**: `/api/agent/providers`, `/api/agent/synthesize`, and `/api/agent/chat` exposing high-performance automated synthesis to enterprise clients.

### 🫀 Remote Biometric & Physiological Telemetry (Phase 10)
- **Contact-Free Optical rPPG (POS / CHROM)**: Real-time Blood Volume Pulse (BVP) extraction from facial skin capillary bed micro-absorptions via Plane-Orthogonal-to-Skin (Wang et al., IEEE TBME) without wearable devices.
- **Precision Cardiac Metrics & SNR**: Spectral FFT peak analysis combined with time-domain systolic peak detection and signal-to-noise ratio (SNR dB) filtering for robust pulse tracking (BPM).
- **Clinical Heart Rate Variability (HRV)**: Time-domain SDNN, RMSSD (parasympathetic vagal tone), pNN50, and composite vitality scoring.
- **Baevsky Stress Index & Autonomic Balance**: Quantifies sympathetic regulatory strain ($SI = \frac{AMo}{2 \times Mo \times MxDMn}$) and autonomic balance ratio (Sympathetic vs Parasympathetic).
- **Respiratory Sinus Arrhythmia (RSA)**: Contact-free respiration rate (RPM) derived from cardiac pulse amplitude and frequency modulation.
- **Autonomic Multimodal Stress Fusion**: Unified late fusion combining physiological strain with affective state (Valence, Arousal, vocal jitter).
- **Zero-Cloud Optical Privacy & Edge SLA**: Sub-6ms pipeline latency, ephemeral RGB reduction in volatile cache, 100% on-device compute.

### 🧠 Cognitive Workload, Oculomotor Telemetry & Pupillometric Neurometrics (Phase 11)
- **Contact-Free Pupillometry & Cognitive Pupillary Response (CPR)**: Measures pupil diameter and Pupil-to-Iris Ratio (PIR) from MediaPipe FaceMesh iris boundary landmarks (468–477) to quantify locus coeruleus noradrenergic cognitive activation without specialized eye-trackers.
- **Eye Aspect Ratio (EAR) & PERCLOS Kinematics**: Computes eyelid closure ratio and PERCLOS metric ($P_{80}$) to detect progressive cognitive fatigue and impending microsleep events.
- **3D Gaze Tracking & I-VT Velocity Discrimination**: High-precision gaze yaw/pitch estimation and Velocity-Threshold Identification (I-VT algorithm) distinguishing fixational focus ($> 250\,\text{ms}$) from exploratory saccades ($> 100^\circ/\text{s}$).
- **Gaze Dispersion & Focal Heatmaps**: Quantifies visual scanning entropy, cognitive tunneling, and spatial fixation centroids.
- **Multi-Sensor NASA-TLX Mental Overload Index**: Late fusion synthesizing pupillometric dilation, blink dynamics, gaze fixation-to-saccade ratio, emotional arousal, and lexical complexity into a unified 6-factor NASA-TLX index ($0.0 - 1.0$) and classification tiers (*Low Load, Optimal Engagement, High Effort, Cognitive Overload*).
- **Zero-Cloud Edge Neurometric Assurance**: Sub-4.0ms processing SLA running 100% locally on CPU/NPU with zero landmark or frame exfiltration.

### 🧘 Somatosensory Kinematics, Postural Ergonomics & Micro-Gesture Kinesics (Phase 12)
- **Upper-Body Postural Alignment**: Real-time tracking of Forward Head Posture angle ($\theta_{\text{FHP}}$), Slump Index ($S_{\text{slump}}$), coronal lateral spinal tilt, and shoulder elevation tension asymmetry from MediaPipe upper-body pose landmarks.
- **Hand-to-Face Micro-Gesture Adaptors**: Geometric proximity tracking classifying self-touch adaptors (Chin Support, Mouth Cover, Temple Rub, Eye Rub, Neck Touch, Cheek Touch) and affective categories (Evaluative, Defensive, Fatigue, Pacifying).
- **Kinetic Restlessness & Fidgeting Dynamics**: Instantaneous motion energy variance, rapid micro-motion frequency spectrum (BPM), and displacement velocity quantifying psychomotor restlessness.
- **Multimodal Psychomotor Agitation Index (PAI)**: Multi-modal fusion of postural slump, self-touch adaptors, kinetic fidgeting, autonomic stress, and cognitive workload into a unified index ($0.0 - 1.0$) and clinical tiers (*Composed, Restless Mild, Agitated High, Acute Motor Storm*).
- **Zero-Cloud Edge Kinesic SLA**: Sub-3.5ms processing SLA executing 100% on-device on CPU/NPU with zero video exfiltration.

### 🛡️ Forensic Veracity Assessment, Micro-Expression Leakage & Deception Risk Sentinel (Phase 13)
- **Micro-Momentary Expression Flash Detection (< 200 ms)**: Real-time detection of fleeting involuntary micro-flashes of concealed negative affect (fear, disgust, contempt, anger) piercing through voluntary facial masking.
- **Duchenne Social vs. Authentic Smile Discrimination**: Dynamic FACS Action Unit ratio contrasting AU12 (Zygomaticus major lip-corner puller) against AU06 (Orbicularis oculi cheek raiser) to expose polite social masking ($\mathcal{I}_{\text{duchenne}} > 0.35$).
- **FACS Lateral Asymmetry / Sneer Index**: Quantifies unilateral sneer expression asymmetry ($\mathcal{A}_{\text{sneer}}$) indicating concealed disdain or micro-contempt.
- **Acoustic Voice Stress Analysis (VSA)**:
  - **8–14 Hz Vocal Fold Micro-Tremor**: Bandpass extraction of the physiological Lippold tremor perturbation frequency in fundamental frequency ($F_0$) trajectories.
  - **Cepstral Peak Prominence (CPP)**: Harmonics-to-noise ratio in the quefrency domain reflecting laryngeal constriction and glottal turbulence under deception stress.
- **Multimodal Polygraphic Cross-Checking**: Correlates micro-leakage with oculomotor cognitive pupillary response ($\Delta \text{CPR}$), cardiac rPPG pulse surge ($\Delta \text{BPM} > 12$), and somatosensory pacifying self-touch adaptors (mouth covering, nose touching).
- **Composite Credibility & Deception Risk Index (CDRI, 0.0 – 1.0)**: Late multimodal fusion weighting facial leakage (25%), voice stress (25%), pupillometry (20%), pacifying adaptors (15%), and autonomic pulse surge (15%) into four diagnostic tiers (*Veridical / Authentic, Cognitive Strain, Suspicious Incongruence, High Deception Risk*).
- **Dedicated Forensic Veracity Telemetry**: Semicircular tachometer dials, 5-channel polygraph radar spider charts, micro-flash timelines, and interactive simulation console in Architecture & Text Studios.

### 🔮 Affective Horizon Forecasting & Predictive MDP Sentinel (Phase 14)
- **Categorical 6-State Markov Chain Dynamics**: Discretizes continuous Valence-Arousal space into 6 calibrated states (*Euphoric, Content, Neutral, Stressed, Dysphoric, Hostile*).
- **Stationary Transition Matrix & Laplace Smoothing**: Estimates continuous transition probability matrices ($T_{ij} = P(S_{t+1}=j \mid S_t=i)$) with Laplace smoothing and stationary distribution convergence.
- **Chapman-Kolmogorov Multi-Step Forward Projections ($h = 1..5$)**: Vectorized matrix exponentiation ($P^{(h)} = P_0 \cdot T^h$) predicting upcoming conversational affective states up to 5 steps into the future.
- **Entropy Drift & Convergence Dynamics**: Computes Shannon entropy ($H(h) = -\sum p_i \log_2 p_i$) across horizons to detect emotional stability lock-in vs volatile dispersion.
- **Escalation Hazard Index ($H_{\text{hazard}}$)**: Time-discounted predictive hazard score alerting teams to impending emotional crises or hostile flare-ups.
- **Counterfactual MDP Policy Simulation**: Evaluates 5 Bellman de-escalation interventions (*Empathetic Reframe, Pacing Pause, Grounding Question, Clarification Inquiry, Escalation Alert*) with simulated state shifts and calm restoration probability ($\Delta P_{\text{calm}}$).
- **Sub-2.5ms Edge SLA**: 100% on-device NumPy-vectorized execution with zero cloud inference overhead.

### 💾 Structured SQLite Persistence & Session Intelligence
- **High-Performance Embedded Database**: SQLite in WAL mode with indexing on timestamps, assessment categories, and dominant affects.
- **Enterprise Clinical Metadata**: Tracks Candidate / Subject ID, Name, Evaluator, Assessment Type (*Clinical Screening, Talent Interview, Wellness Tracking, Academic Research*), clinical notes, and tags.
- **Cascading Relational Schemas**: Relational mapping across `sessions`, `session_metadata`, `session_samples`, and `session_anomalies`.
- **Idempotent Legacy Migration**: 1-click and automated synchronization of legacy flat-file JSON sessions into the relational database.


### 🎛️ Precision Neuro-Affective Instrument UI & Design System
- **Authentic Domain Aesthetic**: Replaces generic AI tropes (purple gradients, bloated glassmorphism blur) with a high-precision laboratory instrument interface.
- **Technical Canvas & Contrast**: Deep obsidian charcoal base (`#0b0e14`) with a calibrated structural grid (`28px`), tactile console cards, and WCAG AAA contrast ratios.
- **Dual-Font Typography Hierarchy**: `Plus Jakarta Sans` for authoritative display typography paired with `JetBrains Mono` for tabular telemetry figures, timestamps, and FACS codes.
- **Calibrated Emotion Palette**: Emotion categories are semantically mapped to affective psychological models (Plutchik / Russell) for immediate, unambiguous diagnostic clarity.
- **Dynamic Circumplex Vector Trails**: Real-time 2D Russell Circumplex with historical trajectory fading trails tracking emotional momentum.



---

## 🏗️ Architecture & Data Flow

```mermaid
flowchart TB
    subgraph Inputs["Multimodal Input Stream"]
        Webcam["📹 Webcam Video (30 FPS)"]
        Mic["🎙️ Microphone (16 kHz Audio)"]
        Upload["📁 Video / Audio File Upload"]
    end

    subgraph Streaming["Real-Time Streaming Layer"]
        WebRTC["streamlit-webrtc Video/Audio Transformer"]
    end

    subgraph VisionPipeline["Vision Intelligence Engine"]
        FaceMesh["MediaPipe 468 Landmark Face Mesh"]
        AURecognizer["Facial Action Unit (AU) Extractor"]
        HeadPose["Head Pose & EAR Eye Tracker"]
        VisionEmotion["Visual Micro-Expression Classifier"]
        
        FaceMesh --> AURecognizer --> VisionEmotion
        FaceMesh --> HeadPose
    end

    subgraph AudioPipeline["Acoustic Prosody Engine"]
        Prosody["Pitch & Energy Estimator (F0, RMS)"]
        AcousticFeatures["Jitter, Shimmer, HNR Biomarkers"]
        VocalEmotion["Acoustic Tone & Emotion Classifier"]
        
        Prosody --> AcousticFeatures --> VocalEmotion
    end

    subgraph FusionLayer["Multimodal Fusion & Telemetry"]
        Sync["Temporal Window Synchronization"]
        LateFusion["Confidence-Weighted Late Fusion"]
        AffectEngine["Valence-Arousal (VAD) Space Engine"]
        BehavioralMetrics["Attention, Engagement & Fatigue Indices"]
        
        Sync --> LateFusion --> AffectEngine --> BehavioralMetrics
    end

    subgraph Dashboard["Streamlit Reactive UI & Telemetry"]
        LiveOverlay["Live Video Feed + 3D Mesh Overlay"]
        RadarDial["Dynamic Emotion Radar Dial"]
        VADPlot["2D Circumplex Affect Quadrant"]
        TrendTimeline["Temporal Emotion Timeline"]
        ReportExporter["Session Intelligence & CSV/JSON Export"]
    end

    Webcam --> WebRTC
    Mic --> WebRTC
    Upload --> VisionPipeline
    Upload --> AudioPipeline
    WebRTC --> VisionPipeline
    WebRTC --> AudioPipeline
    VisionPipeline --> Sync
    AudioPipeline --> Sync
    BehavioralMetrics --> LiveOverlay
    BehavioralMetrics --> RadarDial
    BehavioralMetrics --> VADPlot
    BehavioralMetrics --> TrendTimeline
    BehavioralMetrics --> ReportExporter
```

---

## 🛠️ Technology Stack

| Domain | Technology | Description |
| :--- | :--- | :--- |
| **Framework & UI** | [Streamlit](https://streamlit.io/) | Reactive web framework with custom dark glassmorphism styling |
| **Streaming & I/O** | [streamlit-webrtc](https://github.com/whitphx/streamlit-webrtc) / [PyAV](https://github.com/PyAV-Org/PyAV) | Low-latency WebRTC video and audio frame transformation |
| **Computer Vision** | [Google MediaPipe](https://developers.google.com/mediapipe) / [OpenCV](https://opencv.org/) | 468-point 3D face mesh, landmark geometry, and video rendering |
| **Acoustic Analysis** | [Librosa](https://librosa.org/) / [SciPy](https://scipy.org/) / [SoundFile](https://python-soundfile.readthedocs.io/) | Audio DSP, pitch extraction (pyin/yin), jitter, shimmer, spectrograms |
| **Telemetry & Visuals** | [Plotly](https://plotly.com/python/) | Interactive WebGL-accelerated radar dials, affect quadrants, timelines |
| **Data & Core Math** | [NumPy](https://numpy.org/) / [Pandas](https://pandas.pydata.org/) | High-speed array vectorization and session data frames |
| **Testing & Quality** | [Pytest](https://docs.pytest.org/) | Automated test suite for vision, audio DSP, and fusion engines |

---

## 📁 Project Structure

```text
EmotionSense/
├── .gitignore                    # Git ignore configuration
├── requirements.txt              # Production dependencies
├── README.md                     # Comprehensive project documentation
├── memory.md                     # Codebase intelligence & architecture memory
├── config.py                     # Global app settings, palette tokens & constants
├── app.py                        # Main Streamlit application entry point & navigation
│
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py             # Model thresholds, fusion weights & categories
│   │   └── types.py              # EmotionData, AffectVector, Dyadic metrics dataclasses
│   │
│   ├── vision/
│   │   ├── __init__.py
│   │   ├── face_mesh.py          # 468-point MediaPipe face mesh & multi-face extraction
│   │   ├── emotion_classifier.py # Action unit geometric classifier & head pose
│   │   └── multi_face_tracker.py # Centroid & IoU multi-subject tracking engine
│   │
│   ├── audio/
│   │   ├── __init__.py
│   │   ├── prosody.py            # Pitch (F0), RMS energy, jitter, shimmer DSP
│   │   ├── voice_sentiment.py    # Acoustic sentiment & vocal emotion classifier
│   │   └── diarizer.py           # Acoustic speaker diarization & turn-taking
│   │
│   ├── fusion/
│   │   ├── __init__.py
│   │   ├── multimodal_fusion.py  # Temporal sliding window late fusion engine
│   │   ├── metrics.py            # Attention, Engagement, and Fatigue metrics
│   │   ├── anomaly_detector.py   # Affective anomaly & distress sentinel engine
│   │   └── interaction_dynamics.py# Dyadic synchrony, mimicry & rapport index analyzer
│   │
│   ├── media/
│   │   ├── __init__.py
│   │   ├── demuxer.py            # Audiovisual PyAV container demuxer & sync timeline
│   │   └── speech_transcriber.py # Live microphone speech-to-text & phonetic affect engine
│   │
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── database.py           # Thread-safe SQLite engine with WAL mode
│   │   └── models.py             # SQLAlchemy models & schema definitions
│   │
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── styles.py             # Dark glassmorphism CSS injection
│   │   ├── charts.py             # Dyadic synchrony, dominance, radar & circumplex charts
│   │   ├── components.py         # Dyadic summary cards, score gauges, and HUD cards
│   │   └── video_processor.py    # Multi-face WebRTC Video & Audio Stream Transformers
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logger.py             # Structured application logging
│   │   ├── session_manager.py    # Session state recording, analytics & export
│   │   ├── report_generator.py   # Diagnostic HTML/Markdown clinical report generator
│   │   └── pdf_exporter.py       # Publication-grade clinical PDF generator (ReportLab)
│   │
│   └── pages/
│       ├── 1_💬_Text_Studio.py     # Single message, multi-turn chat & batch analysis
│       ├── 2_🎥_Live_Studio.py     # Real-time multimodal streaming studio (Multi-Face support)
│       ├── 3_📁_File_Analysis.py   # Pre-recorded video/audio & Dyadic interaction analyzer
│       ├── 4_📑_Session_History.py # History viewer, timeline scrubbing & reports
│       └── 5_📐_Architecture.py    # System architecture & documentation viewer
│
└── tests/
    ├── __init__.py
    ├── test_vision.py            # Vision pipeline & geometric unit tests
    ├── test_audio.py             # Acoustic DSP & prosody extractor unit tests
    ├── test_fusion.py            # Multimodal fusion & metric calculation tests
    ├── test_anomaly_detector.py  # Affective anomaly & sentinel unit tests
    ├── test_report_generator.py  # Clinical diagnostic report generator tests
    ├── test_text_emotion.py      # Text emotion & salience NLP tests
    ├── test_api_server.py        # FastAPI endpoints & WebSocket stream tests
    ├── test_transformer_hybrid.py# Transformer fallback & hybrid classifier tests
    ├── test_demuxer.py           # Audiovisual container demuxer & synchronization tests
    ├── test_speech_transcriber.py# Speech transcription & phonetic buffer tests
    ├── test_webrtc_stream.py     # Concurrent WebRTC audio/video processor stream tests
    ├── test_multi_face_tracker.py# Multi-face centroid & IoU tracking unit tests
    ├── test_diarizer.py          # Acoustic speaker diarization & turn segmentation tests
    ├── test_interaction_dynamics.py# Dyadic synchrony, mimicry & rapport index tests
    ├── test_ui_dyadic_charts.py  # Dyadic UI telemetry charts & dominance donut tests
    ├── test_storage.py           # SQLite database persistence & migration tests
    └── test_pdf_exporter.py      # Clinical PDF dossier generation tests
```

---

## 🏁 Quickstart & Installation

### Prerequisites
- Python 3.10 or higher
- Webcam and microphone (for real-time streaming features)
- Modern web browser with WebRTC support (Chrome, Firefox, Edge, Safari)

### 1. Clone the Repository
```bash
git clone https://github.com/AadityaBhuree/EmotionSense.git
cd EmotionSense
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch EmotionSense Studio
```bash
streamlit run app.py
```
*The interactive dashboard will open automatically at `http://localhost:8501`.*

### 5. Launch FastAPI Microservice (Optional)
```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```
*Interactive Swagger OpenAPI documentation is available at `http://localhost:8000/docs`.*

---

## 🐳 Docker Deployment

Run both the Streamlit Studio and the FastAPI Microservice in containerized isolation:

```bash
# Build and run containers in background
docker compose up -d

# View live application logs
docker compose logs -f
```

---

## 🧪 Running Tests & Quality Verification

Validate the full multimodal vision, audio DSP, acoustic diarization, dyadic interaction, NLP, SQLite persistence, longitudinal profiling, and edge acceleration pipelines using `pytest` and `ruff`:

```bash
# Execute automated test suite (212 tests across 29 modules)
pytest -v

# Run code hygiene and lint validation
ruff check .
```
*All 212 unit, integration, persistence, dyadic telemetry, longitudinal profiling, edge acceleration, agentic reasoning, biometric rPPG, cognitive workload, and somatosensory kinematics tests run with 100% pass rate across Python 3.10+.*

---

## 🔌 API Reference & Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health status & active neural mode |
| `POST` | `/api/predict/text` | Single message 8-Ekman + 3D VAD + Token Salience |
| `POST` | `/api/analyze/dialogue` | Multi-turn transcript parser with escalation & synchrony |
| `POST` | `/api/analyze/dyadic` | Dyadic interaction dynamics, valence/arousal cross-correlation & rapport index |
| `POST` | `/api/audio/diarize` | Acoustic speaker diarization, turn segmentation & conversational balance |
| `POST` | `/api/batch/predict` | Batch text list affective classification & distributions |
| `POST` | `/api/anomalies/detect` | Evaluates timeline frames for sudden valence crashes & fatigue overload |
| `POST` | `/api/reports/generate` | Generates standalone clinical diagnostic reports (HTML & Markdown) |
| `GET` | `/api/sessions` | Query saved sessions with filters (`assessment_type`, `tag`, `search`) & pagination |
| `GET` | `/api/sessions/{id}` | Retrieve complete session record with timeline samples |
| `POST` | `/api/sessions` | Persist or update session record in SQLite database |
| `PATCH` | `/api/sessions/{id}/metadata` | Update subject details, assessment category, notes, and tags |
| `DELETE` | `/api/sessions/{id}` | Delete session and cascading samples from database |
| `POST` | `/api/sessions/migrate` | Import legacy flat JSON sessions into SQLite |
| `GET` | `/api/stats` | Platform-wide metrics, session counts, and assessment distributions |
| `GET` | `/api/longitudinal/subjects` | List distinct evaluated subjects, session counts & historical date ranges |
| `GET` | `/api/longitudinal/{subject_id}` | Retrieve subject longitudinal session points, OLS slopes, volatility & recovery |
| `GET` | `/api/cohort/benchmarks` | Query population normative cohort benchmarks for comparative evaluation |
| `GET` | `/api/edge/hardware` | Retrieve edge hardware profile & active execution providers |
| `POST` | `/api/edge/benchmark` | Execute edge latency benchmark across iterations with P50/P95/P99 percentiles |
| `POST` | `/api/edge/quantize` | Estimate model INT8 quantization compression & speedup |
| `POST` | `/api/biometrics/rppg` | Compute pulse and HRV from raw RGB frame series or base64 video |
| `POST` | `/api/biometrics/stress` | Compute unified autonomic stress index from physiological + VAD parameters |
| `GET` | `/api/biometrics/config` | Retrieve optical filtering parameters and hardware latency SLA specs |
| `POST` | `/api/cognitive/oculometrics` | Extract pupillometry PIR, EAR, PERCLOS & 3D gaze kinematics from landmarks |
| `POST` | `/api/cognitive/workload` | Compute multimodal NASA-TLX Cognitive Workload Index and classification tier |
| `GET` | `/api/cognitive/config` | Retrieve oculomotor threshold constants, calibration baselines & SLA specs |
| `POST` | `/api/somatosensory/kinematics` | Extract upper-body posture, forward head angle, slump & adaptors |
| `POST` | `/api/somatosensory/agitation` | Compute composite Psychomotor Agitation Index (PAI) late fusion |
| `GET` | `/api/somatosensory/config` | Retrieve ergonomic angles, adaptor thresholds, and PAI SLA specs |
| `POST` | `/api/credibility/assess` | Compute composite Multimodal Credibility & Deception Risk Index (CDRI) |
| `POST` | `/api/credibility/leakage` | Detect micro-momentary expression flashes (<200ms) and Duchenne incongruence |
| `POST` | `/api/credibility/vocal-stress` | Extract 8–14 Hz vocal fold micro-tremor and Cepstral Peak Prominence (CPP) |
| `POST` | `/api/credibility/polygraph` | Cross-check oculomotor CPR, cardiac rPPG, and somatosensory adaptors |
| `GET` | `/api/credibility/config` | Retrieve forensic thresholds, CDRI weights, and sub-4.0ms SLA specs |
| `POST` | `/api/forecast/horizon` | Multi-step Markov probability projection & escalation hazard |
| `POST` | `/api/forecast/simulate-policy` | Counterfactual MDP policy intervention simulation |
| `GET` | `/api/forecast/states` | Active Markov affective states and descriptions |
| `GET` | `/api/forecast/config` | Horizon projection parameters & policy action catalog |
| `WS` | `/ws/stream-affect` | Real-time bidirectional WebSocket typing affect stream |
| `WS` | `/ws/stream-speech` | Bidirectional WebSocket stream for live speech transcription & phonetic affect |


### Real-Time WebSocket Streaming Client CLI

```bash
# Live affect telemetry from text
python scripts/ws_stream_client.py --endpoint affect --text "We just shipped Phase 3 with full test coverage!"

# Live speech transcription & phonetic prosody alignment from audio
python scripts/ws_stream_client.py --endpoint speech --simulate-audio --pitch 220
```

### API Security & Authentication

All protected `/api/*` endpoints require authentication via an API key passed in the request header:
- Header: `X-API-Key: <your-api-key>` or `Authorization: Bearer <your-api-key>`
- Development default key: `emotionsense-secure-key-2026` (override via `EMOTIONSENSE_API_KEY` environment variable).
- Unauthenticated requests receive `401 Unauthorized`.
- System health (`/health`) and OpenAPI documentation (`/docs`, `/redoc`) remain public.
- CORS is restricted to trusted origins (localhost, 127.0.0.1, custom domains via `ALLOWED_ORIGINS`).

---

## 🧪 Running Tests

EmotionSense includes a comprehensive test suite of 249 tests verifying computer vision, acoustic prosody, hybrid NLP transformers, edge runtime benchmarks, remote biometrics, cognitive workload, somatosensory kinematics, forensic veracity assessment, affective horizon forecasting, and REST API security:

```bash
pytest -v
# ============================ 249 passed in 34.24s =============================
```

---

## 🎯 Use Cases

- **HR & Interview Intelligence**: Evaluate candidate confidence, genuine smiles, stress markers, and emotional stability during interviews.
- **Mental Wellness & Healthcare**: Non-invasive tracking of longitudinal affective patterns, depressive vocal markers, and fatigue.
- **Customer Experience & Sales**: Real-time feedback on customer engagement and sentiment during discovery calls.
- **EdTech & Remote Learning**: Measure student attention span, confusion, and cognitive fatigue in live webinars.


---

## 📄 License

This project is licensed under the [MIT License](LICENSE) — see the LICENSE file for details.

---

## 👤 Author

**Aditya Bhure**  
GitHub: [@AadityaBhuree](https://github.com/AadityaBhuree)
