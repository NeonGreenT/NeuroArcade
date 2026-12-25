# 🧠 NeuroArcade — Interactive Neural Network & AI Game Lab

**Zero-setup, 100% browser-based Neural Network Builder, Multi-Core Neuroevolution & Deep RL Lab, and Universal Tabular ML Playground.**

👉 **Live Demo (GitHub Pages):** [https://neongreent.github.io/NeuroArcade/](https://neongreent.github.io/NeuroArcade/)

---

## ✨ What is NeuroArcade?

NeuroArcade is designed to take complete beginners with **zero AI/ML background** step-by-step into building real, working neural networks — while giving engineers and power users full transparency, live code editing, multi-core speed (**> 1,000,000 steps/sec** in pure TypeScript!), and standalone code export.

### 🧭 1. Guided 6-Stage AI Campaign (For Beginners)
- **Stage 1:** Interactive Single-Neuron Playground (drag weights, bias & sensors live)
- **Stages 2–5:** 4 hands-on **Fix-the-AI Debug Missions** (Reward Hacking, Sensor Blindness, Genetic Inbreeding, DQN Gradient Explosion)
- **Stage 6:** Real-world transfer into the **CSV Data Lab**
- Progressive Disclosure (**Beginner / Pro** mode) + **DE / EN** language toggle + **AI Guide 2.0** with plain-language glossary & troubleshooting cheat sheet.

### 🕹️ 2. 6-Game Arcade Sandbox (Neuroevolution GA & Double DQN)
- **Snake (16 Sensors):** Zero-alloc BFS Flood-Fill + Tail-Reachability — achieves **253/253 Perfect Board Clears** in < 60 generations and **~241 avg on unseen Test Seeds**.
- **Pong (8 Sensors · Self-Play):** Analytical bounce-impact prediction, escalating speed up to `0.14`, and **Hall-of-Fame Self-Play** (your own champion plays the right paddle!).
- **Tetris (13 Sensors · Raw vs. Afterstate):** Toggle live between raw key actions and an AlphaZero-style **Afterstate Value Network** evaluating all legal placements.
- **Pac-Man (14 Sensors):** Zero-alloc BFS shortest-path pellet sensors + top-2 ghost tracking.
- **Pinball & Billiard:** Multi-substep physics & 1-step direct cut-angle shots.
- **Didactic `Raw vs. Engineered Sensors` Toggle:** Mask heuristic sensors in 1 click to see the real impact of Feature Engineering.

### ⚡ 3. Zero-Dependency High-Throughput Engine
- Pure TypeScript `Float32Array` MLP engine (Zero-Alloc `forwardRaw`, Adam Backprop, Double DQN with soft Polyak updates, Behavior Cloning from manual play).
- **Multi-Core Web Worker Pool:** Dynamic Work-Stealing Queue, Zero-Copy Transferable `Float32Array`, `MessageChannel` scheduling, 25s Watchdog timeout.
- **Self-Damping Auto-Tune & Bidirectional Auto-Topology:** Automatically cools mutation upon convergence and tests safe magnitude pruning (`−2` neurons on 3 seeds) or function-preserving **Net2Wider** growth (`+2` neurons without losing weights!).
- **Fair Multi-Seed Evaluation (`1× | 3× | 5×`)**, **Live Population Resize** (zero reset), **Parallel HPO Meta-Optimizer** (3-way Train/Val/Holdout split), **Replay-Race**, and **IndexedDB** persistence.

### 📊 4. Universal Data Lab (2D, Real CSV & External Bridge)
- **2D Decision Boundary Sandbox:** XOR, Circle, Spiral, Linear + paint your own points & watch hidden layers bend the boundary live.
- **Real-World CSV Tabular ML:** Upload any `.csv` (or try 3 built-in real-world datasets). Features **strict Anti-Data-Leakage** (train-only Z-score fit after 80/20 split), automatic **One-Hot Encoding** for text columns, missing-value imputation, **Input Saliency**, **Confusion Matrix + Macro F1-Score**, and a live prediction tester.
- **External Black-Box WebSocket Bridge:** Connect any external Python script, Godot/Unity game, or hardware/PLC simulation via a Gymnasium-style WebSocket protocol (supports **Continuous `-1..+1` actions** & **Gaussian Sensor Noise σ**).
- **Zero-Dependency Code Export:** Export any trained game or CSV model in 1 click to **JavaScript (`.js`)**, **Pure Python (`.py` with interactive CLI)**, or **C / Arduino / ESP32 Header (`.h`, < 2 KB RAM)**.

---

## 🚀 Local Development

```bash
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

### Production Build
```bash
npm run build
npm run preview
```

---

## 🛠️ Tech Stack
- **Frontend:** React 19, TypeScript, Vite 8, Tailwind CSS v4, Monaco Editor, Lucide Icons, HTML5 Canvas2D
- **ML Engine:** 100% custom zero-dependency TypeScript (`Float32Array` + Web Workers + IndexedDB)
