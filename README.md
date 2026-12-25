# NeuroArcade

An interactive neural network lab that runs completely in your browser — no Python setup, no GPU required, no backend.

**Try it live:** [https://neongreent.github.io/NeuroArcade/](https://neongreent.github.io/NeuroArcade/)

---

## Why I built this

Most machine learning tutorials either bury you in math before you ever see something move, or hand you a black-box demo where you can only hit "Play" and watch.

I wanted a middle ground: a place where you can watch neural networks learn classic arcade games in real time, poke at their sensors, break and fix their reward functions, edit the actual code live without losing trained weights, and — once things click — take the exact same network engine and point it at real CSV data or an external script.

Everything runs locally in your browser using plain TypeScript (`Float32Array` + Web Workers), pushing **over 1 million simulation steps per second** across CPU threads on a normal desktop.

---

## What's inside

### 1. Guided 6-Stage Campaign
If you've never touched AI before, start in the **Campaign** tab on the left. It hides the pro cockpit and walks through six short hands-on stages:
1. Drag weights, bias, and inputs on a single neuron to see how it fires.
2. Fix a Snake AI that learned to spin in circles instead of eating apples (*Reward Hacking*).
3. Re-enable a missing velocity sensor on a Pong AI (*Feature Engineering*).
4. Rescue a stuck population from genetic inbreeding (*Exploration vs. Exploitation*).
5. Tame an exploding Deep Q-Network (*Learning Rate & Reward Scaling*).
6. Train a real model on tabular CSV data and run live predictions.

### 2. 6-Game Arcade Sandbox
Switch to **Arcade Sandbox** to experiment freely with **Neuroevolution (GA)** or **Double DQN** across six games:

| Game | Highlights |
| --- | --- |
| **Snake** | 16 sensors (including zero-alloc BFS flood-fill & tail reachability). Reaches **253/253 full board clears** in under 60 generations. |
| **Pong** | Analytical bounce-impact prediction, high-speed rallies, and **Hall-of-Fame Self-Play** (your own champion plays the right paddle). |
| **Tetris** | Toggle live between **Raw Actions** (individual keys) and an **Afterstate Value Network** that scores all legal piece placements. |
| **Pac-Man** | Shortest-path BFS pellet sensors + top-2 ghost tracking. |
| **Pinball & Billiard** | Multi-substep physics and direct cut-angle shots. |

A few tools I found especially useful while experimenting:
- **Raw vs. Engineered Sensors toggle:** Turn off the hand-crafted sensors (BFS flood-fill, impact prediction) with one click to see how much heavy lifting good inputs actually do.
- **Live Code Workbench:** Edit `reward.js`, `architecture.json`, `sensors.js`, and `agent.js` with hot-reload (weights stay intact, with automatic undo backup).
- **Self-damping Auto-Tune & Bidirectional Auto-Topology:** Automatically cools mutation once a run converges, and can grow (`+2` Net2Wider) or safely prune (`-2` with a 3-seed check) hidden neurons without wiping progress.
- **Fair Multi-Seed Eval (`1× / 3× / 5×`), Replay-Race, HPO Tuner, and Behavior Cloning** from playing manually.

### 3. Data Lab (2D, CSV & External Bridge)
Once games make sense, switch to **Data Lab** in the sidebar:
- **2D Sandbox:** Paint your own points or load XOR / Circles / Spirals and watch hidden layers bend the decision boundary live.
- **CSV Tabular ML:** Drop in a `.csv` file (or try one of the 3 built-in datasets). Handles 80/20 train/val splitting before normalization (no data leakage), automatic One-Hot encoding for text columns, missing-value imputation, feature importance, Confusion Matrix + Macro F1-Score, and live predictions.
- **External WebSocket Bridge:** Connect your own Python script, game engine, or hardware sim (`reset` / `step` JSON over WebSocket) with support for continuous `-1..+1` actions and sensor noise.
- **Standalone Export:** Export any trained game or CSV model as zero-dependency **JavaScript (`.js`)**, **Python (`.py`, with interactive CLI)**, or a **C / Arduino / ESP32 header (`.h`)**.

---

## Intentional trade-offs

This is built for **compact tabular and sensor-based networks** (tens to a few thousand parameters). It intentionally skips pixel-based CNNs, custom PyTorch-style autograd graphs, and cloud accounts/backends so that everything stays fast, private, and zero-setup in the browser.

---

## Running locally

```bash
git clone https://github.com/NeonGreenT/NeuroArcade.git
cd NeuroArcade
npm install
npm run dev
```

Then open [http://localhost:5173](http://localhost:5173).

```bash
npm run build   # production build into dist/
```

---

## Stack
React 19 · TypeScript · Vite 8 · Tailwind CSS v4 · Monaco Editor · HTML5 Canvas2D · Web Workers · IndexedDB
