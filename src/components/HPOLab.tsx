import React, { useEffect, useRef, useState } from 'react';
import { Play, Square, Trophy, Sparkles, Check, Cpu, Trash2, Lock, Unlock, Sliders, ShieldCheck } from 'lucide-react';
import { HPOTrialResult, HPOTrialTask } from '../ai/hpoWorker';
import { NeuralNetwork } from '../ai/neuralNet';
import { compileAgentCode } from '../ai/sandbox';
import { ActivationType, AIBlueprintFiles, ArchitectureConfig, GameMeta } from '../ai/types';
import { Lang, TRANSLATIONS } from '../i18n';
import { InfoTip } from './InfoTip';

interface HPOLabProps {
  game: GameMeta;
  currentFiles: AIBlueprintFiles;
  baseConfig: ArchitectureConfig;
  sensorMask: boolean[];
  workerThreads: number;
  lang: Lang;
  onApplyWinner: (
    cfg: ArchitectureConfig,
    weights?: HPOTrialResult['bestWeights'],
    bestScore?: number
  ) => void;
}

type PresetKey = 'fast' | 'standard' | 'deep' | 'endless';

const PRESETS: Record<
  PresetKey,
  { label: string; trials: number; endless: boolean; gens: number; maxSteps: number; valSeeds: number }
> = {
  fast: { label: 'Schnell', trials: 12, endless: false, gens: 25, maxSteps: 1800, valSeeds: 5 },
  standard: { label: 'Gründlich', trials: 30, endless: false, gens: 50, maxSteps: 2500, valSeeds: 5 },
  deep: { label: 'Langzeit (Highscore)', trials: 25, endless: false, gens: 120, maxSteps: 4500, valSeeds: 7 },
  endless: { label: 'Endlos (Über Nacht)', trials: 99999, endless: true, gens: 80, maxSteps: 3500, valSeeds: 5 },
};

const ARCH_CANDIDATES: [number, ActivationType][][] = [
  [[10, 'tanh']],
  [[14, 'tanh']],
  [[16, 'relu']],
  [[20, 'tanh']],
  [[24, 'relu']],
  [[16, 'relu'], [10, 'tanh']],
  [[20, 'tanh'], [12, 'tanh']],
  [[24, 'leakyRelu'], [12, 'tanh']],
  [[12, 'relu'], [8, 'relu']],
];

function randChoice<T>(arr: T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}
function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function generateCandidateConfig(
  base: ArchitectureConfig,
  topResults: HPOTrialResult[],
  trialId: number,
  lockArchitecture: boolean
): ArchitectureConfig {
  // Evolutionary Meta-Search: after first 8 broad explorations, 70% mutate a Top-3 winner!
  if (topResults.length >= 3 && trialId > 8 && Math.random() < 0.7) {
    const parent = randChoice(topResults.slice(0, Math.min(3, topResults.length))).config;
    const pop = clamp(
      Math.round(parent.ga.populationSize + (Math.random() - 0.5) * 32),
      32,
      180
    );
    const mutRate = Number(
      clamp(parent.ga.mutationRate + (Math.random() - 0.5) * 0.08, 0.03, 0.45).toFixed(3)
    );
    const mutStr = Number(
      clamp(parent.ga.mutationStrength + (Math.random() - 0.5) * 0.16, 0.06, 0.85).toFixed(3)
    );
    const cross = Number(
      clamp(parent.ga.crossoverRate + (Math.random() - 0.5) * 0.25, 0.15, 0.95).toFixed(2)
    );
    const tSize = clamp(
      Math.round((parent.ga.tournamentSize ?? 4) + (Math.random() - 0.5) * 3),
      2,
      9
    );
    const elite = clamp(Math.round(pop * (0.08 + Math.random() * 0.12)), 2, Math.floor(pop * 0.25));
    const hiddenLayers = lockArchitecture
      ? base.hiddenLayers.map((l) => ({ ...l }))
      : parent.hiddenLayers.map((l) => ({
          units:
            Math.random() < 0.35
              ? clamp(l.units + (Math.random() < 0.5 ? -4 : 4), 6, 36)
              : l.units,
          activation: l.activation,
        }));
    return {
      ...parent,
      name: `HPO #${trialId} (Evolviert)`,
      algorithm: 'ga',
      hiddenLayers,
      outputActivation: lockArchitecture ? base.outputActivation : parent.outputActivation,
      ga: {
        populationSize: pop,
        eliteCount: elite,
        mutationRate: mutRate,
        mutationStrength: mutStr,
        crossoverRate: cross,
        tournamentSize: tSize,
        autoTune: Math.random() < 0.7 ? (parent.ga.autoTune ?? true) : !parent.ga.autoTune,
      },
    };
  }

  // Broad exploration sample
  const arch = randChoice(ARCH_CANDIDATES);
  const pop = randChoice([40, 60, 80, 100, 120, 150]);
  return {
    ...base,
    name: `HPO #${trialId} (Explore)`,
    algorithm: 'ga',
    hiddenLayers: lockArchitecture
      ? base.hiddenLayers.map((l) => ({ ...l }))
      : arch.map(([units, activation]) => ({ units, activation })),
    outputActivation: lockArchitecture
      ? base.outputActivation
      : randChoice(['tanh', 'linear'] as ActivationType[]),
    ga: {
      populationSize: pop,
      eliteCount: Math.max(2, Math.round(pop * (0.08 + Math.random() * 0.12))),
      mutationRate: Number((0.05 + Math.random() * 0.28).toFixed(3)),
      mutationStrength: Number((0.12 + Math.random() * 0.52).toFixed(3)),
      crossoverRate: Number((0.3 + Math.random() * 0.6).toFixed(2)),
      tournamentSize: randChoice([2, 3, 4, 5, 6, 8]),
      autoTune: Math.random() < 0.65,
    },
  };
}

export const HPOLab: React.FC<HPOLabProps> = ({
  game,
  currentFiles,
  baseConfig,
  sensorMask,
  workerThreads,
  lang,
  onApplyWinner,
}) => {
  const t = TRANSLATIONS[lang];
  const [activePreset, setActivePreset] = useState<PresetKey | 'custom'>('fast');
  const [trialsCount, setTrialsCount] = useState(12);
  const [endless, setEndless] = useState(false);
  const [gensPerTrial, setGensPerTrial] = useState(25);
  const [maxStepsPerRun, setMaxStepsPerRun] = useState(1800);
  const [valSeeds, setValSeeds] = useState(5);
  const [lockArchitecture, setLockArchitecture] = useState(false);

  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<HPOTrialResult[]>([]);
  const [activeWorkers, setActiveWorkers] = useState(0);
  const [appliedTrialId, setAppliedTrialId] = useState<number | null>(null);
  const [holdoutNote, setHoldoutNote] = useState<{
    trialId: number;
    avg: number;
    min: number;
    max: number;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const workersRef = useRef<Worker[]>([]);
  const runIdRef = useRef(0);
  const nextTrialIdRef = useRef(1);
  const resultsRef = useRef<HPOTrialResult[]>([]);
  const runningRef = useRef(false);

  const maxWorkers = Math.max(1, workerThreads);

  const applyPreset = (key: PresetKey) => {
    const p = PRESETS[key];
    setActivePreset(key);
    setTrialsCount(p.trials);
    setEndless(p.endless);
    setGensPerTrial(p.gens);
    setMaxStepsPerRun(p.maxSteps);
    setValSeeds(p.valSeeds);
  };

  useEffect(() => {
    stopSearch();
    setResults([]);
    resultsRef.current = [];
    setAppliedTrialId(null);
    setError(null);
  }, [game.id]);

  useEffect(() => {
    const runHoldoutCheck = () => {
    const top = results[0];
    if (!top || !top.bestWeights) return;
    const net = NeuralNetwork.deserialize(top.bestWeights);
    const ag = compileAgentCode(currentFiles.agentCode);
    if (!ag.fn) return;
    const env = game.createEnv();
    const numActions = game.actionLabels.length;
    const scores: number[] = [];
    // 10 completely untouched Holdout Seeds (separate from Train & HPO Val seeds!)
    for (let k = 0; k < 10; k++) {
      const init = env.reset(990000 + k * 211, Math.max(2500, maxStepsPerRun));
      let obs = init.observation;
      let done = init.done;
      let steps = 0;
      while (!done && steps < 4000) {
        const masked =
          sensorMask.length === obs.length ? obs.map((v, i) => (sensorMask[i] ? v : 0)) : obs;
        const raw = ag.fn(masked, (inp) => net.forwardRaw(inp) as unknown as number[], {
          algorithm: 'ga',
          epsilon: 0,
          numActions,
          step: steps,
          generation: 1,
        });
        const act = Math.max(0, Math.min(numActions - 1, Math.floor(Number(raw) || 0)));
        const r = env.step(act);
        obs = r.observation;
        done = r.done;
        steps++;
      }
      scores.push(env.getScore());
    }
    const avg = Number((scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1));
    setHoldoutNote({
      trialId: top.trialId,
      avg,
      min: Math.min(...scores),
      max: Math.max(...scores),
    });
  };

  return () => {
      runningRef.current = false;
      for (const w of workersRef.current) w.terminate();
      workersRef.current = [];
    };
  }, []);

  const stopSearch = () => {
    runningRef.current = false;
    runIdRef.current++;
    setRunning(false);
    setActiveWorkers(0);
    for (const w of workersRef.current) w.terminate();
    workersRef.current = [];
  };

  const startSearch = () => {
    stopSearch();
    setError(null);
    const myRunId = ++runIdRef.current;
    runningRef.current = true;
    setRunning(true);

    const targetTrials = endless ? 99999 : Math.max(1, trialsCount);
    let launched = 0;
    let inFlight = 0;

    const dispatchTo = (worker: Worker) => {
      if (!runningRef.current || runIdRef.current !== myRunId) return;
      if (launched >= targetTrials) {
        if (inFlight === 0) {
          runningRef.current = false;
          setRunning(false);
        }
        return;
      }
      launched++;
      inFlight++;
      setActiveWorkers(inFlight);

      const trialId = nextTrialIdRef.current++;
      const sorted = [...resultsRef.current].sort(
        (a, b) => b.valAvgScore - a.valAvgScore || b.trainBestScore - a.trainBestScore
      );
      const candidate = generateCandidateConfig(baseConfig, sorted, trialId, lockArchitecture);

      const task: HPOTrialTask = {
        runId: myRunId,
        trialId,
        gameId: game.id,
        generations: gensPerTrial,
        maxStepsPerRun: game.id === 'billiard' ? Math.min(1000, maxStepsPerRun) : maxStepsPerRun,
        valSeeds,
        config: candidate,
        rewardCode: currentFiles.rewardCode,
        agentCode: currentFiles.agentCode,
        sensorsCode: currentFiles.sensorsCode,
        sensorMask: [...sensorMask],
        baseSeed: 30000 + trialId * 17,
      };
      worker.postMessage(task);
    };

    const count = Math.min(maxWorkers, targetTrials);
    for (let i = 0; i < count; i++) {
      const w = new Worker(new URL('../ai/hpoWorker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (ev: MessageEvent<HPOTrialResult>) => {
        if (ev.data.runId !== myRunId) return;
        inFlight = Math.max(0, inFlight - 1);
        setActiveWorkers(inFlight);

        if (ev.data.error) {
          setError(ev.data.error);
          stopSearch();
          return;
        }

        const nextList = [...resultsRef.current, ev.data].sort(
          (a, b) =>
            b.valAvgScore - a.valAvgScore ||
            b.trainBestScore - a.trainBestScore ||
            b.trainBestFitness - a.trainBestFitness
        );
        resultsRef.current = nextList.slice(0, 60);
        setResults(resultsRef.current);

        if (runningRef.current && launched < targetTrials) {
          dispatchTo(w);
        } else if (inFlight === 0) {
          runningRef.current = false;
          setRunning(false);
        }
      };
      workersRef.current.push(w);
      dispatchTo(w);
    }
  };

  const runHoldoutCheck = () => {
    const top = results[0];
    if (!top || !top.bestWeights) return;
    const net = NeuralNetwork.deserialize(top.bestWeights);
    const ag = compileAgentCode(currentFiles.agentCode);
    if (!ag.fn) return;
    const env = game.createEnv();
    const numActions = game.actionLabels.length;
    const scores: number[] = [];
    // 10 completely untouched Holdout Seeds (separate from Train & HPO Val seeds!)
    for (let k = 0; k < 10; k++) {
      const init = env.reset(990000 + k * 211, Math.max(2500, maxStepsPerRun));
      let obs = init.observation;
      let done = init.done;
      let steps = 0;
      while (!done && steps < 4000) {
        const masked =
          sensorMask.length === obs.length ? obs.map((v, i) => (sensorMask[i] ? v : 0)) : obs;
        const raw = ag.fn(masked, (inp) => net.forwardRaw(inp) as unknown as number[], {
          algorithm: 'ga',
          epsilon: 0,
          numActions,
          step: steps,
          generation: 1,
        });
        const act = Math.max(0, Math.min(numActions - 1, Math.floor(Number(raw) || 0)));
        const r = env.step(act);
        obs = r.observation;
        done = r.done;
        steps++;
      }
      scores.push(env.getScore());
    }
    const avg = Number((scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1));
    setHoldoutNote({
      trialId: top.trialId,
      avg,
      min: Math.min(...scores),
      max: Math.max(...scores),
    });
  };

  return (
    <div className="space-y-3 rounded-2xl border border-slate-800/80 bg-[#080d1a] p-4">
      {/* Header & Start/Stop */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-400">
            <Sparkles className="h-4 w-4" />
            {t.hpoTitle} ({maxWorkers} {t.threadsLabel})
            <InfoTip
              align="left"
              title="Hyperparameter Optimization (HPO)"
              body="Testet automatisch dutzende Kombinationen aus Netzwerk-Architektur, Aktivierungen, Mutation, Turniergröße und Auto-Tune parallel auf allen Kernen und bewertet sie auf unbekannten Test-Seeds."
              tip="Für echte Highscores bei Snake/Tetris lieber 80–150 Generationen pro Trial wählen, damit keine reinen Frühstarter gewinnen!"
            />
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            Findet automatisch optimale Parameter für <strong className="text-slate-200">{game.name}</strong>{' '}
            (nutzt deine aktuelle <code>reward.js</code> & <code>agent.js</code>).
          </p>
        </div>

        <div className="flex items-center gap-2">
          {!running ? (
            <button
              onClick={startSearch}
              className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-cyan-500 to-emerald-500 px-3.5 py-1.5 text-xs font-bold text-slate-950 shadow-lg shadow-cyan-500/20 hover:from-cyan-400 hover:to-emerald-400"
            >
              <Play className="h-3.5 w-3.5" /> {t.hpoStart}
            </button>
          ) : (
            <button
              onClick={stopSearch}
              className="flex items-center gap-1.5 rounded-lg bg-rose-500/25 px-3.5 py-1.5 text-xs font-semibold text-rose-200 ring-1 ring-rose-500/50 hover:bg-rose-500/35"
            >
              <Square className="h-3.5 w-3.5" /> {t.hpoStop}
            </button>
          )}

          {results.length > 0 && !running && (
            <>
              <button
                onClick={runHoldoutCheck}
                title="3-Wege-Split: Prüft Platz #1 auf 10 völlig unberührten Holdout-Seeds (gegen HPO-Meta-Overfitting!)"
                className="flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1.5 font-mono text-[11px] font-semibold text-emerald-300 hover:bg-emerald-500/25"
              >
                <ShieldCheck className="h-3.5 w-3.5" /> Holdout-Check (#1)
              </button>
              <button
                onClick={() => {
                  setResults([]);
                  resultsRef.current = [];
                  setAppliedTrialId(null);
                  setHoldoutNote(null);
                }}
                title="Leaderboard leeren"
                className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:text-rose-400"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            </>
          )}
        </div>
      </div>

      {/* Presets + Fine-Grained Custom Config */}
      <div className="space-y-2.5 rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="flex items-center gap-1 text-[11px] font-medium text-slate-400">
              <Sliders className="h-3.5 w-3.5 text-violet-400" /> Presets:
            </span>
            {(Object.keys(PRESETS) as PresetKey[]).map((k) => (
              <button
                key={k}
                disabled={running}
                onClick={() => applyPreset(k)}
                className={`rounded-lg px-2.5 py-1 font-mono text-[11px] transition disabled:opacity-50 ${
                  activePreset === k
                    ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                    : 'bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                {PRESETS[k].label}
              </button>
            ))}
          </div>

          <button
            disabled={running}
            onClick={() => setLockArchitecture((l) => !l)}
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-mono text-[11px] transition disabled:opacity-50 ${
              lockArchitecture
                ? 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40'
                : 'border border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200'
            }`}
          >
            {lockArchitecture ? <Lock className="h-3 w-3" /> : <Unlock className="h-3 w-3" />}
            {lockArchitecture ? t.hpoLockOn : t.hpoLockOff}
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 pt-1 text-xs sm:grid-cols-4">
          {/* Trials */}
          <label className="space-y-1">
            <div className="flex items-center justify-between text-slate-400">
              <span>Trials</span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={running}
                  onClick={() => {
                    setEndless((e) => !e);
                    setActivePreset('custom');
                  }}
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                    endless ? 'bg-violet-500/25 text-violet-300' : 'bg-slate-900 text-slate-500'
                  }`}
                >
                  ∞
                </button>
                <span className="font-mono text-cyan-300">{endless ? '∞' : trialsCount}</span>
              </div>
            </div>
            <input
              type="range"
              disabled={running || endless}
              min={5}
              max={100}
              step={5}
              value={endless ? 100 : Math.min(100, trialsCount)}
              onChange={(e) => {
                setEndless(false);
                setTrialsCount(Number(e.target.value));
                setActivePreset('custom');
              }}
              className="w-full accent-cyan-400 disabled:opacity-40"
            />
          </label>

          {/* Generations per Trial */}
          <label className="space-y-1">
            <div className="flex items-center justify-between text-slate-400">
              <span>Gen / Trial</span>
              <span className="font-mono text-cyan-300">{gensPerTrial}</span>
            </div>
            <input
              type="range"
              disabled={running}
              min={10}
              max={250}
              step={5}
              value={gensPerTrial}
              onChange={(e) => {
                setGensPerTrial(Number(e.target.value));
                setActivePreset('custom');
              }}
              className="w-full accent-cyan-400 disabled:opacity-40"
            />
          </label>

          {/* Max Steps per Run */}
          <label className="space-y-1">
            <div className="flex items-center justify-between text-slate-400">
              <span>Max Steps</span>
              <span className="font-mono text-cyan-300">{maxStepsPerRun}</span>
            </div>
            <input
              type="range"
              disabled={running}
              min={800}
              max={8000}
              step={200}
              value={maxStepsPerRun}
              onChange={(e) => {
                setMaxStepsPerRun(Number(e.target.value));
                setActivePreset('custom');
              }}
              className="w-full accent-cyan-400 disabled:opacity-40"
            />
          </label>

          {/* Validation Seeds */}
          <label className="space-y-1">
            <div className="flex items-center justify-between text-slate-400">
              <span>Test-Seeds</span>
              <span className="font-mono text-cyan-300">{valSeeds}</span>
            </div>
            <input
              type="range"
              disabled={running}
              min={3}
              max={12}
              step={1}
              value={valSeeds}
              onChange={(e) => {
                setValSeeds(Number(e.target.value));
                setActivePreset('custom');
              }}
              className="w-full accent-cyan-400 disabled:opacity-40"
            />
          </label>
        </div>
      </div>

      {/* Live Status Bar */}
      {running && (
        <div className="flex items-center justify-between rounded-xl border border-cyan-500/30 bg-cyan-950/20 px-3 py-2 font-mono text-xs text-cyan-200">
          <span className="flex items-center gap-2">
            <Cpu className="h-4 w-4 animate-pulse text-cyan-400" />
            {activeWorkers} parallele Trials rechnen… ({results.length}
            {!endless ? ` / ${trialsCount}` : ''} fertig · {gensPerTrial} Gen/Trial)
          </span>
          <span className="text-[11px] text-slate-400">
            Bewertung: {valSeeds} unbekannte Test-Seeds
          </span>
        </div>
      )}

      {holdoutNote && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/40 bg-emerald-950/25 px-3 py-2 font-mono text-xs text-emerald-200">
          <span>
            <strong>Holdout-Endnote (Trial #{holdoutNote.trialId}, 10 unberührte Seeds):</strong>{' '}
            Ø <strong className="text-emerald-300">{holdoutNote.avg}</strong> (Min {holdoutNote.min}{' '}
            / Max {holdoutNote.max}) — echter Train / Val / Holdout Split!
          </span>
          <button
            onClick={() => setHoldoutNote(null)}
            className="text-[11px] text-slate-400 hover:text-white"
          >
            ✕
          </button>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 px-3 py-2 font-mono text-xs text-rose-200">
          Fehler in reward.js / agent.js: {error}
        </div>
      )}

      {/* Leaderboard */}
      {results.length === 0 ? (
        <div className="flex h-[250px] flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-slate-800 bg-slate-950/40 p-6 text-center">
          <Trophy className="h-9 w-9 text-amber-400/50" />
          <div className="text-sm font-medium text-slate-200">
            Noch keine HPO-Trials abgeschlossen
          </div>
          <p className="max-w-md text-xs text-slate-400">
            Wähle ein Preset (oder stell oben frei ein) und klicke{' '}
            <strong className="text-cyan-300">HPO-Suche starten</strong> – alle {maxWorkers}{' '}
            CPU-Threads testen parallel verschiedene Configs und ranken sie nach echtem Test-Score.
          </p>
        </div>
      ) : (
        <div className="max-h-[360px] overflow-y-auto rounded-xl border border-slate-800 bg-slate-950/70">
          <table className="w-full text-left font-mono text-[11px]">
            <thead className="sticky top-0 border-b border-slate-800 bg-slate-950 text-[10px] uppercase text-slate-400">
              <tr>
                <th className="px-2.5 py-2">Rang</th>
                <th className="px-2.5 py-2">Architektur</th>
                <th className="px-2.5 py-2">GA-Parameter</th>
                <th className="px-2.5 py-2 text-right">Test-Ø ({valSeeds} Seeds)</th>
                <th className="px-2.5 py-2 text-right">Train-Best</th>
                <th className="px-2.5 py-2 text-right">Aktion</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {results.map((r, i) => {
                const archStr = r.config.hiddenLayers
                  .map((l) => `${l.units} ${l.activation}`)
                  .join(' → ');
                const applied = appliedTrialId === r.trialId;
                const runHoldoutCheck = () => {
    const top = results[0];
    if (!top || !top.bestWeights) return;
    const net = NeuralNetwork.deserialize(top.bestWeights);
    const ag = compileAgentCode(currentFiles.agentCode);
    if (!ag.fn) return;
    const env = game.createEnv();
    const numActions = game.actionLabels.length;
    const scores: number[] = [];
    // 10 completely untouched Holdout Seeds (separate from Train & HPO Val seeds!)
    for (let k = 0; k < 10; k++) {
      const init = env.reset(990000 + k * 211, Math.max(2500, maxStepsPerRun));
      let obs = init.observation;
      let done = init.done;
      let steps = 0;
      while (!done && steps < 4000) {
        const masked =
          sensorMask.length === obs.length ? obs.map((v, i) => (sensorMask[i] ? v : 0)) : obs;
        const raw = ag.fn(masked, (inp) => net.forwardRaw(inp) as unknown as number[], {
          algorithm: 'ga',
          epsilon: 0,
          numActions,
          step: steps,
          generation: 1,
        });
        const act = Math.max(0, Math.min(numActions - 1, Math.floor(Number(raw) || 0)));
        const r = env.step(act);
        obs = r.observation;
        done = r.done;
        steps++;
      }
      scores.push(env.getScore());
    }
    const avg = Number((scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1));
    setHoldoutNote({
      trialId: top.trialId,
      avg,
      min: Math.min(...scores),
      max: Math.max(...scores),
    });
  };

  return (
                  <tr
                    key={r.trialId}
                    className={i === 0 ? 'bg-emerald-950/20' : 'hover:bg-slate-900/50'}
                  >
                    <td className="px-2.5 py-2 font-bold">
                      <span className={i === 0 ? 'text-amber-300' : 'text-slate-400'}>
                        #{i + 1} {i === 0 ? '★' : ''}
                      </span>
                      <div className="text-[9.5px] font-normal text-slate-500">
                        Trial {r.trialId} · {(r.durationMs / 1000).toFixed(1)}s
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-cyan-300">
                      [{archStr}]
                      <div className="text-[9.5px] text-slate-500">
                        Out: {r.config.outputActivation}
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-slate-300">
                      Pop {r.config.ga.populationSize} · Mut{' '}
                      {(r.config.ga.mutationRate * 100).toFixed(0)}%/
                      {r.config.ga.mutationStrength.toFixed(2)}
                      <div className="text-[9.5px] text-slate-500">
                        T{r.config.ga.tournamentSize ?? 4} · Cross{' '}
                        {(r.config.ga.crossoverRate * 100).toFixed(0)}% ·{' '}
                        {r.config.ga.autoTune ? 'AutoTune AN' : 'Fix'}
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-right">
                      <span className="text-sm font-bold text-emerald-300">{r.valAvgScore}</span>
                      <div className="text-[9.5px] text-slate-500">
                        {r.valMinScore}–{r.valMaxScore}
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-right text-slate-300">
                      {r.trainBestScore}
                      <div className="text-[9.5px] text-slate-500">Fit {r.trainBestFitness}</div>
                    </td>
                    <td className="px-2.5 py-2 text-right">
                      <button
                        onClick={() => {
                          onApplyWinner(r.config, r.bestWeights, r.trainBestScore);
                          setAppliedTrialId(r.trialId);
                        }}
                        className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[10.5px] font-semibold transition ${
                          applied
                            ? 'bg-emerald-500/25 text-emerald-300 ring-1 ring-emerald-500/50'
                            : 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40 hover:bg-cyan-500/30'
                        }`}
                      >
                        {applied ? <Check className="h-3 w-3" /> : null}
                        {applied ? t.hpoApplied : t.hpoApply}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
