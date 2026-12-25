import React, { useRef, useState } from 'react';
import { Plug, Play, Square, Copy, Check, Download, Radio } from 'lucide-react';
import { NeuralNetwork } from '../ai/neuralNet';
import { ExportLang, generateStandaloneCode, triggerFileDownload } from '../ai/codeExport';
import { NeuralGraph } from './NeuralGraph';
import { NetworkSnapshot } from '../ai/types';

const PYTHON_BRIDGE_STARTER = `"""
NeuroArcade External Environment Bridge — Minimaler Python WebSocket-Server
Installation: pip install websockets
Start:        python neuro_bridge_env.py
Danach in NeuroArcade -> Daten-Lab -> Externe Bridge auf "Verbinden & Trainieren" klicken!
"""
import asyncio, json, math, random, websockets

async def handle(ws):
    # Beispiel: 1D-Balance / Regler (2 Inputs -> 1 kontinuierlicher Output -1..+1)
    pos, vel, step = 0.0, 0.0, 0
    async for raw in ws:
        msg = json.loads(raw)
        if msg["type"] == "reset":
            pos = random.uniform(-0.6, 0.6)
            vel, step = 0.0, 0
            await ws.send(json.dumps({"obs": [pos, vel]}))
        elif msg["type"] == "step":
            act = msg["action"]
            force = float(act[0]) if isinstance(act, list) else (-1.0 if act == 0 else 1.0)
            vel = max(-1.0, min(1.0, vel * 0.92 + force * 0.08))
            pos += vel * 0.15
            step += 1
            reward = 1.0 - abs(pos) - 0.1 * abs(force)
            done = abs(pos) > 1.5 or step >= 150
            await ws.send(json.dumps({"obs": [pos, vel], "reward": reward, "done": done}))

async def main():
    print("NeuroArcade Bridge Server laeuft auf ws://localhost:8765 ...")
    async with websockets.serve(handle, "localhost", 8765):
        await asyncio.Future()

asyncio.run(main())
`;

export const ExternalBridgePanel: React.FC = () => {
  const [url, setUrl] = useState('ws://localhost:8765');
  const [inputDim, setInputDim] = useState(2);
  const [outputDim, setOutputDim] = useState(1);
  const [actionMode, setActionMode] = useState<'continuous' | 'discrete'>('continuous');
  const [sensorNoise, setSensorNoise] = useState(0.02);
  const [popSize, setPopSize] = useState(24);
  const [hiddenUnits, setHiddenUnits] = useState(10);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState('Bereit — starte deinen WebSocket-Server (Python / Unity / SPS) und klicke Verbinden.');
  const [gen, setGen] = useState(0);
  const [bestFit, setBestFit] = useState(0);
  const [avgFit, setAvgFit] = useState(0);
  const [snap, setSnap] = useState<NetworkSnapshot | null>(null);
  const [copied, setCopied] = useState(false);

  const runningRef = useRef(false);
  const wsRef = useRef<WebSocket | null>(null);
  const bestNetRef = useRef<NeuralNetwork | null>(null);

  const addNoise = (obs: number[], sigma: number) => {
    if (sigma <= 0) return obs;
    return obs.map((v) => {
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      return v + z * sigma;
    });
  };

  const stopBridge = () => {
    runningRef.current = false;
    setRunning(false);
    try {
      wsRef.current?.close();
    } catch {
      // ignore
    }
    wsRef.current = null;
    setStatus('Verbindung getrennt.');
  };

  const startBridge = () => {
    if (runningRef.current) return;
    setStatus(`Verbinde mit ${url} …`);
    const ws = new WebSocket(url);
    wsRef.current = ws;

    const sendAndWait = (payload: unknown): Promise<Record<string, unknown>> =>
      new Promise((resolve, reject) => {
        const onMsg = (ev: MessageEvent) => {
          ws.removeEventListener('message', onMsg);
          try {
            resolve(JSON.parse(String(ev.data)) as Record<string, unknown>);
          } catch (e) {
            reject(e);
          }
        };
        const onClose = () => {
          ws.removeEventListener('message', onMsg);
          reject(new Error('WebSocket geschlossen'));
        };
        ws.addEventListener('message', onMsg);
        ws.addEventListener('close', onClose, { once: true });
        ws.send(JSON.stringify(payload));
      });

    ws.onopen = async () => {
      runningRef.current = true;
      setRunning(true);
      setStatus(`🟢 Verbunden mit ${url} — Black-Box-Evolution läuft!`);
      const outAct = actionMode === 'continuous' ? 'tanh' : 'linear';
      let nets = Array.from(
        { length: popSize },
        () => new NeuralNetwork([inputDim, hiddenUnits, outputDim], ['tanh', outAct])
      );
      bestNetRef.current = nets[0].clone();
      let g = 1;

      try {
        while (runningRef.current) {
          const scored: { net: NeuralNetwork; fit: number }[] = [];
          for (let i = 0; i < nets.length && runningRef.current; i++) {
            const net = nets[i];
            const init = await sendAndWait({ type: 'reset', agent: i, gen: g });
            let obs = Array.isArray(init.obs) ? (init.obs as number[]) : new Array(inputDim).fill(0);
            let done = false;
            let fit = 0;
            let steps = 0;

            while (!done && steps < 2000 && runningRef.current) {
              const noisy = addNoise(obs, sensorNoise);
              const out = net.forwardRaw(noisy);
              let action: number | number[];
              if (actionMode === 'continuous') {
                action = Array.from(out);
              } else {
                let bestA = 0;
                for (let k = 1; k < out.length; k++) if (out[k] > out[bestA]) bestA = k;
                action = bestA;
              }
              const stepRes = await sendAndWait({ type: 'step', action });
              obs = Array.isArray(stepRes.obs) ? (stepRes.obs as number[]) : obs;
              fit += Number(stepRes.reward ?? 0);
              done = Boolean(stepRes.done);
              steps++;
            }
            scored.push({ net, fit });
          }

          if (!runningRef.current || scored.length === 0) break;
          scored.sort((a, b) => b.fit - a.fit);
          const best = scored[0];
          const avg = scored.reduce((a, x) => a + x.fit, 0) / scored.length;
          bestNetRef.current = best.net.clone();
          best.net.forward(new Array(inputDim).fill(0));
          setSnap(best.net.getSnapshot());
          setGen(g);
          setBestFit(Number(best.fit.toFixed(2)));
          setAvgFit(Number(avg.toFixed(2)));

          const eliteN = Math.max(2, Math.floor(popSize * 0.25));
          const next: NeuralNetwork[] = [];
          for (let i = 0; i < eliteN; i++) next.push(scored[i].net.clone());
          while (next.length < popSize) {
            const p = scored[Math.floor(Math.random() * eliteN)].net.clone();
            p.mutate(0.12, 0.22);
            next.push(p);
          }
          nets = next;
          g++;
        }
      } catch (err) {
        if (runningRef.current) {
          setStatus(`⚠️ Verbindung unterbrochen: ${(err as Error).message}`);
        }
      } finally {
        stopBridge();
      }
    };

    ws.onerror = () => {
      setStatus(`❌ Keine Verbindung zu ${url} — läuft dein Python/Unity/SPS-Server?`);
      setRunning(false);
      runningRef.current = false;
    };
  };

  const handleExport = (lang: ExportLang) => {
    if (!bestNetRef.current) return;
    const out = generateStandaloneCode(bestNetRef.current, lang, {
      title: `external_${actionMode}_model`,
      inputLabels: Array.from({ length: inputDim }, (_, i) => `in_${i}`),
      outputLabels: Array.from({ length: outputDim }, (_, i) => `out_${i}`),
      taskType: actionMode === 'continuous' ? 'regression' : 'classification',
    });
    triggerFileDownload(out.filename, out.code, out.mime);
  };

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-7">
        <div className="rounded-xl border border-cyan-500/30 bg-[#080d1a] p-4 text-xs">
          <div className="mb-2 flex items-center justify-between">
            <div className="flex items-center gap-2 font-semibold uppercase tracking-wider text-cyan-300">
              <Plug className="h-4 w-4" /> Externe Black-Box Environment Bridge (WebSocket)
            </div>
            <span className="flex items-center gap-1 font-mono text-[11px] text-slate-400">
              <Radio className={`h-3.5 w-3.5 ${running ? 'animate-pulse text-emerald-400' : 'text-slate-600'}`} />
              {running ? 'LIVE' : 'OFFLINE'}
            </span>
          </div>
          <p className="mb-3 text-slate-400">
            Docke <strong className="text-white">jedes fremde Spiel, Python-Skript, Godot/Unity-Projekt oder SPS/Hardware-Sim</strong>{' '}
            an — ohne das Zielsystem umzubauen! Unterstützt <strong className="text-emerald-300">stetige Stellgrößen (-1..+1)</strong>{' '}
            und <strong className="text-amber-300">Sensor-Rauschen (σ)</strong> für echte Hardware (ESP32/Arduino).
          </p>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            <label className="sm:col-span-2">
              <div className="mb-1 text-[10.5px] text-slate-400">WebSocket-URL</div>
              <input
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                disabled={running}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white"
              />
            </label>
            <label>
              <div className="mb-1 text-[10.5px] text-slate-400">Aktions-Typ</div>
              <select
                value={actionMode}
                disabled={running}
                onChange={(e) => setActionMode(e.target.value as 'continuous' | 'discrete')}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-xs text-white"
              >
                <option value="continuous">Stetig (-1..+1 / PWM)</option>
                <option value="discrete">Diskret (Tasten-Index)</option>
              </select>
            </label>
          </div>

          <div className="mt-2.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            <label>
              <div className="mb-1 text-[10.5px] text-slate-400">Inputs (obs)</div>
              <input
                type="number"
                min={1}
                max={64}
                disabled={running}
                value={inputDim}
                onChange={(e) => setInputDim(Math.max(1, Number(e.target.value) || 1))}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-white"
              />
            </label>
            <label>
              <div className="mb-1 text-[10.5px] text-slate-400">Outputs (action)</div>
              <input
                type="number"
                min={1}
                max={16}
                disabled={running}
                value={outputDim}
                onChange={(e) => setOutputDim(Math.max(1, Number(e.target.value) || 1))}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-white"
              />
            </label>
            <label>
              <div className="mb-1 text-[10.5px] text-slate-400">Hidden / Pop</div>
              <div className="flex gap-1">
                <input
                  type="number"
                  min={4}
                  max={64}
                  disabled={running}
                  value={hiddenUnits}
                  onChange={(e) => setHiddenUnits(Math.max(4, Number(e.target.value) || 8))}
                  className="w-1/2 rounded-lg border border-slate-700 bg-slate-950 px-1.5 py-1 font-mono text-xs text-white"
                  title="Hidden Neuronen"
                />
                <input
                  type="number"
                  min={8}
                  max={100}
                  disabled={running}
                  value={popSize}
                  onChange={(e) => setPopSize(Math.max(8, Number(e.target.value) || 20))}
                  className="w-1/2 rounded-lg border border-slate-700 bg-slate-950 px-1.5 py-1 font-mono text-xs text-white"
                  title="Population"
                />
              </div>
            </label>
            <label>
              <div className="mb-1 text-[10.5px] text-slate-400">Sensor-Rauschen σ ({sensorNoise.toFixed(2)})</div>
              <input
                type="range"
                min={0}
                max={0.2}
                step={0.01}
                value={sensorNoise}
                onChange={(e) => setSensorNoise(Number(e.target.value))}
                className="mt-1.5 w-full accent-amber-400"
              />
            </label>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-3">
            <div className="flex items-center gap-2">
              {!running ? (
                <button
                  onClick={startBridge}
                  className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 font-semibold text-slate-950 hover:bg-emerald-400"
                >
                  <Play className="h-3.5 w-3.5" /> Verbinden & Trainieren
                </button>
              ) : (
                <button
                  onClick={stopBridge}
                  className="flex items-center gap-1.5 rounded-lg bg-rose-500/20 px-3 py-1.5 font-semibold text-rose-300 ring-1 ring-rose-500/40"
                >
                  <Square className="h-3.5 w-3.5" /> Stoppen
                </button>
              )}
              {bestNetRef.current && (
                <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-2 py-1 text-[10.5px]">
                  <Download className="h-3 w-3 text-emerald-400" />
                  {(['js', 'py', 'c'] as ExportLang[]).map((l) => (
                    <button
                      key={l}
                      onClick={() => handleExport(l)}
                      className="rounded px-1.5 py-0.5 font-mono uppercase text-cyan-300 hover:bg-cyan-500/20"
                    >
                      .{l === 'c' ? 'h' : l}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <div className="flex gap-3 font-mono text-[11px]">
              <span className="text-slate-400">Gen: <strong className="text-white">{gen}</strong></span>
              <span className="text-slate-400">Best: <strong className="text-emerald-400">{bestFit}</strong></span>
              <span className="text-slate-400">Ø: <strong className="text-cyan-300">{avgFit}</strong></span>
            </div>
          </div>
          <div className="mt-2 rounded-lg bg-slate-950/80 px-2.5 py-1.5 font-mono text-[11px] text-slate-300">
            {status}
          </div>
        </div>

        {/* Ready-to-copy Python Starter Server */}
        <div className="rounded-xl border border-slate-800 bg-[#080d1a] p-3 text-xs">
          <div className="mb-2 flex items-center justify-between">
            <span className="font-mono text-[11px] font-semibold uppercase text-emerald-300">
              🐍 Kopierfertiger Python Starter-Server (28 Zeilen, Gymnasium-Stil)
            </span>
            <button
              onClick={() => {
                void navigator.clipboard.writeText(PYTHON_BRIDGE_STARTER);
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              }}
              className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200 hover:text-white"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
              {copied ? 'Kopiert ✓' : 'Code kopieren'}
            </button>
          </div>
          <pre className="max-h-60 overflow-auto rounded-lg bg-slate-950 p-3 font-mono text-[10.5px] leading-relaxed text-slate-300">
            {PYTHON_BRIDGE_STARTER}
          </pre>
        </div>
      </div>

      <div className="space-y-3 lg:col-span-5">
        <NeuralGraph
          snapshot={snap}
          inputLabels={Array.from({ length: inputDim }, (_, i) => `obs[${i}]`)}
          actionLabels={Array.from({ length: outputDim }, (_, i) =>
            actionMode === 'continuous' ? `Stellwert ${i}` : `Aktion ${i}`
          )}
          compact
        />
        <div className="rounded-xl border border-slate-800 bg-[#080d1a] p-3.5 text-xs text-slate-400">
          <div className="mb-1 font-semibold text-white">Protokoll (JSON über WebSocket):</div>
          <ul className="list-disc space-y-1 pl-4 font-mono text-[10.5px]">
            <li>NeuroArcade → Server: <span className="text-cyan-300">{`{"type":"reset"}`}</span></li>
            <li>Server → NeuroArcade: <span className="text-emerald-300">{`{"obs":[0.12, -0.4]}`}</span></li>
            <li>NeuroArcade → Server: <span className="text-cyan-300">{`{"type":"step","action":[0.65]}`}</span></li>
            <li>Server → NeuroArcade: <span className="text-emerald-300">{`{"obs":[...],"reward":1.2,"done":false}`}</span></li>
          </ul>
        </div>
      </div>
    </div>
  );
};
