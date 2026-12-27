# Real-Time Dynamic Sign Language Recognition System with LLM-Based Sentence Formation

An offline, hardware-free AI system that translates dynamic American Sign Language (ASL) gestures into grammatically coherent sentences in real time (**<500 ms latency**), built as both a **Desktop Application** and an **Android Mobile Application**.

## Recognition & Publication

* **VOIS Innovation Marathon 2.0 (2026):** Ranked **Top 5 out of 630+ teams** across Maharashtra, Karnataka, and Gujarat; awarded a **₹2,00,000** prize/grant.
* **IEEE Publication:** Based on our published research paper at **IEEE 5th ASIANCON 2025** — DOI: 10.1109/ASIANCON66527.2025.11280661).

## Key Features

* **On-Device & Offline:** Runs locally without requiring cloud connectivity or specialized sensor hardware.
* **Low-Latency Inference:** Iteratively optimized to achieve **<500 ms** detection latency.
* **Multi-Platform Deployment:** Includes a desktop application (with LLM-based automatic sentence formation from detected gestures) and an Android mobile app for accessibility on the go.

## Repository Structure

```text
VOISTechHackathonTeam75/
├── android_app/ # Mobile application for on-device ASL recognition
├── desktop_app/ # Desktop application with LLM-based sentence formation
├── model01_lstm/ # Experiment 1: LSTM architecture
├── model02_bilstm/ # Experiment 2: Bidirectional LSTM architecture
├── model03_gru/ # Experiment 3: GRU architecture
├── model04_1dcnn_attention/ # Experiment 4: 1D-CNN + Attention architecture
├── model05_1dcnn/ # Experiment 5: 1D-CNN architecture
├── actions_v2.pkl # Serialized label/action class mapping
├── asl_model_v2_static.tflite # Quantized TFLite model (static gestures)
├── asl_model_v2_with_blank.tflite # Quantized TFLite model (with blank/idle class)
└── requirements.txt # Python dependencies
```

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/Stef-on-Github/VOISTechHackathonTeam75.git](https://github.com/Stef-on-Github/VOISTechHackathonTeam75.git)
cd VOISTechHackathonTeam75
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**Desktop App:** Navigate to `desktop_app/` and run the main application entry point.

**Android App:** Open `android_app/` in Android Studio to build and deploy to an Android device.

**Model Notebooks:** Open any of the `model01_*–model05_*` folders in Jupyter Notebook to inspect training and evaluation workflows.

## Team & Mentorship

**Stephen Mhetre (Team Lead)** — @Stef-on-Github

**Pranav Narwade** — @PranaVNarwade04

**Prathamesh Kudale**- @prathameshk1401

**Faculty Mentor:** Prof. Dr. Sagar Shinde (NMIET, Pune)

**Organizers:** Vodafone Idea Foundation (VOIS) & Edunet Foundation
