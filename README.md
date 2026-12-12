---
title: VisionOps Smart Surveillance
emoji: 🛡️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# VisionOps — Smart CCTV Surveillance System

**VisionOps** is an AI-powered surveillance prototype built for rapid investor demonstrations. Upload 1–5 clean photos of a target person, let the system synthesize CCTV-degraded facial features (**CCTV Domain Adaptation Lab**), and analyze CCTV or crowd footage with persistent tracking, sticky identity locking, and side-by-side visual evidence verification.

---

## Key Capabilities (V1 — Person CCTV Demo)
- **CCTV Domain Adaptation**: Automatically simulates *Low-Res (44px)*, *Motion Blur*, *Night IR*, *H.264 Compression*, *Overhead Tilt*, and *Partial Shadow* on aligned face crops to build a resilient multi-condition embedding gallery (SCRFD + ArcFace).
- **Sticky Track Identity Fusion**: Pairs **YOLO11 + ByteTrack** full-body tracking with temporal identity voting—once a person is confirmed, their label stays locked even when they briefly turn away from the camera.
- **Investor SOC Dashboard**: Real-time progress tracking, browser-ready H.264 annotated playback, clickable detection timeline, and side-by-side *Enrolled Portrait vs. CCTV Capture* evidence cards.
- **Phase 2 Ready (Vehicles)**: Architecture and UI roadmap designed for dual-mode Vehicle Re-ID (DINOv2/CLIP visual embeddings + fuzzy License Plate OCR).

---

## Running on Google Colab (Free T4 GPU — Recommended for Demos)
1. Open [`notebooks/visionops_colab.ipynb`](notebooks/visionops_colab.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Run all cells to install dependencies, build the dashboard, and launch a public `https://*.trycloudflare.com` demo URL.

## Deploying on Hugging Face Spaces (Free Docker Space)
1. Create a new **Space** on Hugging Face and select **Docker** as the SDK.
2. Push or mirror this repository (`master` branch) to your Space.
3. Hugging Face automatically reads the YAML header above, builds `Dockerfile`, and exposes VisionOps on port `7860`.

> **Licensing Note**: Default InsightFace `buffalo_l` pre-trained weights are licensed for non-commercial research and evaluation. For commercial production deployment, swap in commercially cleared face recognition weights.
