import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  StepForward,
  Cpu,
  Grid2x2,
  Eye,
  Flag,
  Gamepad2,
  Download,
  Upload,
  BookOpen,
  Code2,
  Sliders,
  Zap,
  Trophy,
  Activity,
  GraduationCap,
  CheckCircle2,
  Circle,
  FlaskConical,
  FastForward,
  Undo2,
  Sparkles,
  Globe,
  Save,
  Database,
  Compass,
  PanelLeftClose,
  PanelLeftOpen,
} from 'lucide-react';
import { generateStandaloneCode, ExportLang, triggerFileDownload } from './ai/codeExport';
import { localizeBlueprintFiles } from './games/codeTemplates';
import { idbGet, idbSet } from './ai/storage';
import { parseArchitecture } from './ai/sandbox';
import { TrainingEngine } from './ai/trainer';
import { MultiCoreGAPool } from './ai/workerPool';
import {
  AIBlueprintFiles,
  AlgorithmType,
  ArchitectureConfig,
  GameEnvironment,
  GameId,
  NetworkSnapshot,
  SerializedModel,
} from './ai/types';
import { AIGuideModal, GuideTab } from './components/AIGuideModal';
import { CampaignView } from './components/CampaignView';
import { CodeTabKey, CodeWorkbench } from './components/CodeWorkbench';
import { DataLab } from './components/DataLab';
import { HPOLab } from './components/HPOLab';
import { InfoTip } from './components/InfoTip';
import { MetricsChart, SavedRunCurve } from './components/MetricsChart';
import { MissionCenter } from './components/MissionCenter';
import { NeuralGraph } from './components/NeuralGraph';
import { ReplayRace } from './components/ReplayRace';
import { SensorInspector } from './components/SensorInspector';
import { VisualArchBuilder } from './components/VisualArchBuilder';
import { DEBUG_MISSIONS, DebugMission } from './games/missions';
import { GAME_LIST, GAMES_REGISTRY } from './games/registry';
import { getDefaultWorkerCount, getHardwareThreads, getSavedLang, Lang, TRANSLATIONS } from './i18n';

type ViewMode = 'parallel' | 'single' | 'replay' | 'hpo' | 'manual';
type RightPanelMode = 'builder' | 'sensors' | 'code';
type UIMode = 'beginner' | 'pro';

const RUN_COLORS = ['#f472b6', '#fbbf24', '#34d399', '#a78bfa'];
const storageKeyFor = (id: GameId) => `neuroarcade_files_v1_${id}`;
const modelStorageKeyFor = (id: GameId) => `neuroarcade_model_v1_${id}`;
const slotsStorageKeyFor = (id: GameId) => `neuroarcade_slots_v1_${id}`;

interface SavedCheckpoint {
  id: string;
  label: string;
  savedAt: string;
  bestScore: number;
  generation: number;
  files: AIBlueprintFiles;
  model: SerializedModel;
}

function loadCheckpoints(id: GameId): SavedCheckpoint[] {
  try {
    const raw = localStorage.getItem(slotsStorageKeyFor(id));
    if (raw) return JSON.parse(raw) as SavedCheckpoint[];
  } catch { /* ignore */ }
  return [];
}

function loadSavedFiles(id: GameId, fallback: AIBlueprintFiles): AIBlueprintFiles {
  try {
    const raw = localStorage.getItem(storageKeyFor(id));
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<AIBlueprintFiles>;
    if (parsed.architectureJson && parsed.rewardCode && parsed.agentCode) {
      return parsed as AIBlueprintFiles;
    }
  } catch {
    // ignore storage errors
  }
  return fallback;
}

export default function App() {
  const [gameId, setGameId] = useState<GameId>('snake');
  const [workspaceMode, setWorkspaceMode] = useState<'campaign' | 'games' | 'datalab'>('games');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const game = GAMES_REGISTRY[gameId];

  const [files, setFiles] = useState<AIBlueprintFiles>(() =>
    loadSavedFiles('snake', GAMES_REGISTRY.snake.defaultBlueprint)
  );
  const loadedGameIdRef = useRef<GameId>('snake');
  const [dirty, setDirty] = useState(false);
  const [codeTab, setCodeTab] = useState<CodeTabKey>('reward.js');
  const [codeError, setCodeError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const [viewMode, setViewMode] = useState<ViewMode>('parallel');
  const [rightMode, setRightMode] = useState<RightPanelMode>('builder');
  const [running, setRunning] = useState(true);
  const [speed, setSpeed] = useState<number>(5);
  const [headless, setHeadless] = useState(false);
  const [multiCore, setMultiCore] = useState(false);
  const [selfPlay, setSelfPlay] = useState(false);
  const [afterstateMode, setAfterstateMode] = useState(false);
  const [workerThreads, setWorkerThreads] = useState<number>(getDefaultWorkerCount);
  const [lang, setLang] = useState<Lang>(getSavedLang);
  const [uiMode, setUiMode] = useState<UIMode>(() => {
    try {
      const v = localStorage.getItem('neuroarcade_uimode');
      if (v === 'beginner' || v === 'pro') return v;
    } catch { /* ignore */ }
    return 'pro';
  });
  const [activeMissionId, setActiveMissionId] = useState<string | null>(null);
  const [solvedMissions, setSolvedMissions] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem('neuroarcade_solved_missions');
      if (raw) return JSON.parse(raw) as string[];
    } catch { /* ignore */ }
    return [];
  });
  const [completedStages, setCompletedStages] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem('neuroarcade_campaign_stages');
      if (raw) return JSON.parse(raw) as string[];
    } catch { /* ignore */ }
    return [];
  });
  const markStageDone = (stageId: string) => {
    setCompletedStages((prev) => {
      if (prev.includes(stageId)) return prev;
      const next = [...prev, stageId];
      try {
        localStorage.setItem('neuroarcade_campaign_stages', JSON.stringify(next));
      } catch { /* ignore */ }
      return next;
    });
  };
  const [maxSteps, setMaxSteps] = useState<number | null>(null);
  const t = TRANSLATIONS[lang];
  const hwThreads = getHardwareThreads();
  const isBeginner = uiMode === 'beginner';
  const [stepsPerSec, setStepsPerSec] = useState(0);
  const [showCoach, setShowCoach] = useState(true);
  const [guideOpen, setGuideOpen] = useState(false);
  const [guideTab, setGuideTab] = useState<GuideTab>('basics');
  const [editedCodeOnce, setEditedCodeOnce] = useState(false);
  const [usedReplayOnce, setUsedReplayOnce] = useState(false);
  const [usedDqnOnce, setUsedDqnOnce] = useState(false);
  const [focusedSlot, setFocusedSlot] = useState<number | null>(null);
  const [probeMode, setProbeMode] = useState(false);
  const [probeObs, setProbeObs] = useState<number[]>([]);
  const [demoCount, setDemoCount] = useState(0);
  const [bcResult, setBcResult] = useState<string | null>(null);
  const [checkpoints, setCheckpoints] = useState<SavedCheckpoint[]>([]);
  const [runHistory, setRunHistory] = useState<SavedRunCurve[]>([]);
  const [valResult, setValResult] = useState<{
    avgScore: number;
    minScore: number;
    maxScore: number;
    trainBest: number;
  } | null>(null);

  // Live UI telemetry state (throttled ~12 Hz so React stays super smooth)
  const [hudTick, setHudTick] = useState(0);
  const [netSnapshot, setNetSnapshot] = useState<NetworkSnapshot | null>(null);

  const engineRef = useRef<TrainingEngine | null>(null);
  const poolRef = useRef<MultiCoreGAPool | null>(null);
  const visibleSlotsRef = useRef<number[]>([]);
  if (!poolRef.current) poolRef.current = new MultiCoreGAPool();
  const parallelCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const singleCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const manualCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const manualEnvRef = useRef<GameEnvironment | null>(null);
  const demoSamplesRef = useRef<{ obs: number[]; action: number }[]>([]);
  const pressedKeysRef = useRef<Set<string>>(new Set());
  const lastKeyRef = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Parsed architecture config for the visual builder
  const parsedArch = useMemo(() => parseArchitecture(files.architectureJson).config, [files.architectureJson]);

  // Initialize / switch game (loads LocalStorage auto-save if present)
  useEffect(() => {
    poolRef.current?.stop();
    setMultiCore(false);
    setSelfPlay(false);
    setAfterstateMode(false);
    const meta = GAMES_REGISTRY[gameId];
    const initialFiles = loadSavedFiles(gameId, meta.defaultBlueprint);
    loadedGameIdRef.current = gameId;
    setFiles(initialFiles);
    setDirty(false);
    setCodeError(null);
    setStatusMsg(null);
    setFocusedSlot(null);
    setProbeMode(false);
    setProbeObs([]);
    demoSamplesRef.current = [];
    setDemoCount(0);
    setBcResult(null);
    setRunHistory([]);
    setValResult(null);
    setCheckpoints(loadCheckpoints(gameId));
    // Also check IndexedDB for large checkpoint lists beyond 5MB localStorage limit
    void idbGet<SavedCheckpoint[]>(slotsStorageKeyFor(gameId)).then((idbCps) => {
      if (Array.isArray(idbCps) && idbCps.length > 0) {
        setCheckpoints((cur) => (idbCps.length >= cur.length ? idbCps : cur));
      }
    });

    try {
      engineRef.current = new TrainingEngine(meta, initialFiles);
    } catch {
      setFiles(meta.defaultBlueprint);
      engineRef.current = new TrainingEngine(meta, meta.defaultBlueprint);
    }
    engineRef.current.maxStepsPerRun = maxSteps;
    engineRef.current.onTopologyChanged = (nextCfg) => {
      setFiles((prev) => ({
        ...prev,
        architectureJson: JSON.stringify(nextCfg, null, 2),
      }));
    };

    // Auto-restore last trained weights & best score from localStorage (survives Vite reloads & F5!)
    try {
      const rawModel = localStorage.getItem(modelStorageKeyFor(gameId));
      if (rawModel) {
        const saved = JSON.parse(rawModel) as SerializedModel;
        const err = engineRef.current.importModel(saved);
        if (!err) {
          engineRef.current.generation = Math.max(1, saved.generation || 1);
          setAfterstateMode(engineRef.current.afterstateMode);
          setSelfPlay(engineRef.current.selfPlay);
          setStatusMsg(
            `Auto-Restore ✓ Letztes Netz geladen (Best Score: ${saved.bestScore}, Gen ${saved.generation})`
          );
        }
      }
    } catch {
      // ignore corrupted/incompatible old weights
    }

    const mEnv = meta.createEnv();
    mEnv.reset(42, null);
    manualEnvRef.current = mEnv;
    setNetSnapshot(engineRef.current.getActiveNetworkSnapshot());
    setHudTick((t) => t + 1);
  }, [gameId]);

  // Auto-save edited files to localStorage (guarded against mount/game-switch race!)
  useEffect(() => {
    if (loadedGameIdRef.current !== gameId) return;
    try {
      localStorage.setItem(storageKeyFor(gameId), JSON.stringify(files));
    } catch {
      // ignore quota errors
    }
  }, [gameId, files]);

  // Auto-save trained weights every 5 seconds & before page unload (survives reloads & HMR!)
  useEffect(() => {
    const saveWeights = () => {
      const eng = engineRef.current;
      if (!eng) return;
      const model = eng.exportModel();
      if (!model) return;
      try {
        localStorage.setItem(modelStorageKeyFor(gameId), JSON.stringify(model));
      } catch {
        // ignore quota errors
      }
    };
    const iv = window.setInterval(saveWeights, 5000);
    window.addEventListener('beforeunload', saveWeights);
    return () => {
      saveWeights();
      window.clearInterval(iv);
      window.removeEventListener('beforeunload', saveWeights);
    };
  }, [gameId]);

  // Terminate worker pool on unmount
  useEffect(() => {
    return () => {
      poolRef.current?.dispose();
    };
  }, []);

  // Persist language & UI mode
  useEffect(() => {
    try {
      localStorage.setItem('neuroarcade_lang', lang);
      localStorage.setItem('neuroarcade_uimode', uiMode);
      localStorage.setItem('neuroarcade_solved_missions', JSON.stringify(solvedMissions));
    } catch {
      // ignore
    }
  }, [lang, uiMode, solvedMissions]);

  // Live check if active Fix-the-AI mission is solved!
  useEffect(() => {
    if (!activeMissionId || !engineRef.current) return;
    if (solvedMissions.includes(activeMissionId)) return;
    const m = DEBUG_MISSIONS.find((x) => x.id === activeMissionId);
    if (!m) return;
    const eng = engineRef.current;
    const solved = m.checkSolved({
      gameId,
      algorithm: eng.config.algorithm,
      bestScore: eng.bestScoreEver,
      valAvgScore: valResult?.avgScore ?? null,
      maskedSensorCount: eng.sensorMask.filter((v) => !v).length,
    });
    if (solved) {
      setSolvedMissions((prev) => (prev.includes(m.id) ? prev : [...prev, m.id]));
      setStatusMsg(`🎉 Mission ${m.number} (${m.title}) GELÖST!`);
    }
  }, [hudTick, valResult, activeMissionId, gameId, solvedMissions]);

  const handleStartMission = (m: DebugMission) => {
    poolRef.current?.stop();
    setMultiCore(false);
    setWorkspaceMode('games');
    setUiMode('beginner');
    setGameId(m.gameId);
    setActiveMissionId(m.id);
    setValResult(null);
    // Defer applying mission files slightly if switching game so gameId effect doesn't overwrite
    setTimeout(() => {
      setFiles(m.brokenFiles);
      setDirty(false);
      setRightMode(m.targetRightTab);
      if (m.targetCodeTab) setCodeTab(m.targetCodeTab);
      setViewMode('parallel');
      const meta = GAMES_REGISTRY[m.gameId];
      const eng = new TrainingEngine(meta, m.brokenFiles);
      eng.maxStepsPerRun = maxSteps;
      if (m.brokenSensorMask) {
        eng.sensorMask = [...m.brokenSensorMask];
      }
      engineRef.current = eng;
      setRunning(true);
      setStatusMsg(`Mission ${m.number} geladen: ${m.title}`);
      setNetSnapshot(eng.getActiveNetworkSnapshot());
      setHudTick((x) => x + 1);
    }, 30);
  };

  // Keep worker pool thread count synced with user selection
  useEffect(() => {
    poolRef.current?.setWorkerCount(workerThreads);
  }, [workerThreads]);

  // Local Mentor Bridge (dev only): stream live telemetry & receive live mentor commands
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    const timer = window.setInterval(() => {
      const eng = engineRef.current;
      if (!eng) return;

      // 1. Push live telemetry snapshot
      const payload = {
        connected: true,
        gameId,
        viewMode,
        uiMode,
        algorithm: eng.config.algorithm,
        running,
        multiCore,
        workerThreads,
        speed,
        generation: eng.generation,
        episode: eng.episode,
        totalSteps: eng.totalSteps,
        stepsPerSec,
        bestScoreEver: eng.bestScoreEver,
        bestFitnessEver: Number.isFinite(eng.bestFitnessEver)
          ? Number(eng.bestFitnessEver.toFixed(2))
          : 0,
        lastGenBestScore: eng.lastGenBestScore,
        lastGenAvgScore: eng.lastGenAvgScore,
        stagnationGens: eng.stagnationGens,
        autoTuneStatus: eng.autoTuneStatus,
        epsilon: eng.epsilon,
        lastLoss: eng.lastLoss,
        paramCount: eng.getParamCount(),
        sensorMask: eng.sensorMask,
        valResult,
        runtimeError: eng.runtimeError,
        recentMetrics: eng.metrics.slice(-15),
        config: eng.config,
        rewardCode: files.rewardCode,
      };
      fetch('/__lab/state', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }).catch(() => {});

      // 2. Poll any incoming mentor commands
      fetch('/__lab/command')
        .then((r) => r.json())
        .then((data: { commands?: Record<string, unknown>[] }) => {
          if (!data.commands?.length) return;
          for (const cmd of data.commands) {
            const note = typeof cmd.note === 'string' ? cmd.note : 'Mentor-Anpassung angewendet';
            if (cmd.type === 'switchGame' && typeof cmd.gameId === 'string') {
              setGameId(cmd.gameId as GameId);
              setStatusMsg(`🤖 ${note}`);
            } else if (cmd.type === 'setConfig' && cmd.config) {
              const nextFiles: AIBlueprintFiles = {
                ...files,
                architectureJson: JSON.stringify(cmd.config, null, 2),
                rewardCode: typeof cmd.rewardCode === 'string' ? cmd.rewardCode : files.rewardCode,
              };
              setFiles(nextFiles);
              applyCodeFiles(nextFiles);
              setStatusMsg(`🤖 ${note}`);
            } else if (cmd.type === 'setReward' && typeof cmd.rewardCode === 'string') {
              const nextFiles: AIBlueprintFiles = { ...files, rewardCode: cmd.rewardCode };
              setFiles(nextFiles);
              applyCodeFiles(nextFiles);
              setStatusMsg(`🤖 ${note}`);
            } else if (cmd.type === 'runTestSeeds') {
              handleRunValidationCheck();
              setStatusMsg(`🤖 ${note}`);
            } else if (cmd.type === 'setRunning' && typeof cmd.running === 'boolean') {
              setRunning(cmd.running);
            } else if (cmd.type === 'setMultiCore' && typeof cmd.multiCore === 'boolean') {
              setMultiCore(cmd.multiCore);
              if (cmd.multiCore) setRunning(true);
            } else if (cmd.type === 'reset') {
              handleResetTraining();
              setStatusMsg(`🤖 ${note}`);
            }
          }
        })
        .catch(() => {});
    }, 1000);
    return () => window.clearInterval(timer);
  }, [gameId, viewMode, uiMode, running, multiCore, workerThreads, speed, stepsPerSec, valResult, files]);

  // Multi-Core Web Worker Pool lifecycle (GA mode)
  useEffect(() => {
    const pool = poolRef.current;
    const engine = engineRef.current;
    if (!pool || !engine) return;

    const shouldRunPool =
      multiCore &&
      running &&
      engine.config.algorithm === 'ga' &&
      viewMode !== 'manual' &&
      viewMode !== 'replay' &&
      viewMode !== 'hpo';

    if (!shouldRunPool) {
      pool.stop();
      return;
    }

    let lastUi = 0;
    pool.start(
      engine,
      files,
      () => {
        const now = performance.now();
        if (now - lastUi > 120) {
          lastUi = now;
          setHudTick((t) => (t + 1) % 100000);
        }
      },
      (err) => {
        setCodeError(err);
        setMultiCore(false);
      }
    );

    return () => {
      pool.stop();
    };
  }, [multiCore, running, viewMode, files, gameId]);

  // Keyboard listener for Manual Play mode
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (viewMode !== 'manual') return;
      if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', ' '].includes(e.key)) {
        e.preventDefault();
      }
      pressedKeysRef.current.add(e.key);
      lastKeyRef.current = e.key;
    };
    const onKeyUp = (e: KeyboardEvent) => {
      pressedKeysRef.current.delete(e.key);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [viewMode]);

  // Main 60 FPS simulation & canvas render loop
  useEffect(() => {
    let rafId = 0;
    let lastHud = 0;
    let lastCanvasDraw = 0;
    let lastThroughputTime = performance.now();
    let lastThroughputSteps = engineRef.current?.totalSteps ?? 0;
    let stepAccum = 0;
    let manualAccum = 0;
    let lastTime = performance.now();

    const frame = (now: number) => {
      const dt = Math.min(50, now - lastTime);
      lastTime = now;
      const engine = engineRef.current;

      if (engine && viewMode !== 'manual' && viewMode !== 'replay' && viewMode !== 'hpo') {
        const poolActive = multiCore && running && engine.config.algorithm === 'ga';
        if (running && !engine.runtimeError && !poolActive) {
          if (speed === -1) {
            // TRUE CPU-MAX: dynamic time budget per frame (~24ms normal / ~28ms headless => stays >= 30 FPS!)
            const budgetMs = headless ? 28 : 24;
            const deadline = performance.now() + budgetMs;
            while (performance.now() < deadline && !engine.runtimeError) {
              engine.tick(12);
            }
          } else {
            // Game-tuned 1x base speed so Snake/Pac-Man/Billiard feel readable and Pinball feels crisp!
            const baseTps: Record<GameId, number> = {
              snake: 9,
              pacman: 9,
              billiard: 10,
              tetris: 12,
              pong: 48,
              pinball: 36,
            };
            const ticksPerSec = (baseTps[gameId] ?? 16) * speed;
            stepAccum += (dt / 1000) * ticksPerSec;
            const maxPerFrame = speed >= 100 ? 600 : 120;
            const nTicks = Math.min(maxPerFrame, Math.floor(stepAccum));
            if (nTicks > 0) {
              stepAccum -= nTicks;
              engine.tick(nTicks);
            }
          }
        }

        // Skip / throttle canvas rendering in headless, multiCore, or ultra-fast modes
        const renderIntervalMs =
          headless || poolActive ? Infinity : speed === -1 || speed >= 100 ? 85 : 0;
        const shouldDrawCanvas = !headless && !poolActive && now - lastCanvasDraw >= renderIntervalMs;

        if (shouldDrawCanvas) {
          lastCanvasDraw = now;

          // Render Parallel Grid: Live-Top 30 + 6 diverse slots when population > 36!
          if (viewMode === 'parallel' && parallelCanvasRef.current) {
            const canvas = parallelCanvasRef.current;
            const ctx = canvas.getContext('2d');
            if (ctx) {
              const totalCount = engine.slots.length;
              let displayIndices: number[];
              if (totalCount <= 36) {
                displayIndices = Array.from({ length: totalCount }, (_, i) => i);
              } else {
                const rankedIndices = engine.slots
                  .map((s, idx) => ({ idx, key: (s.done ? -1e6 : 0) + s.fitness }))
                  .sort((a, b) => b.key - a.key)
                  .map((x) => x.idx);
                const top30 = rankedIndices.slice(0, 30);
                const tail = rankedIndices.slice(30);
                const stride = Math.max(1, Math.floor(tail.length / 6));
                const diverse6 = Array.from(
                  { length: Math.min(6, tail.length) },
                  (_, k) => tail[k * stride]
                );
                displayIndices = [...top30, ...diverse6];
              }
              visibleSlotsRef.current = displayIndices;

              const visibleCount = displayIndices.length;
              const cols = Math.ceil(Math.sqrt(visibleCount));
              const rows = Math.ceil(visibleCount / cols);
              const cellW = Math.floor(canvas.width / cols);
              const cellH = Math.floor(canvas.height / rows);
              const leadIdx = engine.getLeadSlotIndex();

              ctx.fillStyle = '#050811';
              ctx.fillRect(0, 0, canvas.width, canvas.height);

              for (let cellIdx = 0; cellIdx < visibleCount; cellIdx++) {
                const realIdx = displayIndices[cellIdx];
                const slot = engine.slots[realIdx];
                const col = cellIdx % cols;
                const row = Math.floor(cellIdx / cols);
                const x = col * cellW;
                const y = row * cellH;
                const pad = 2;

                ctx.save();
                ctx.beginPath();
                ctx.rect(x + pad, y + pad, cellW - pad * 2, cellH - pad * 2);
                ctx.clip();
                ctx.translate(x + pad, y + pad);
                slot.env.render(ctx, cellW - pad * 2, cellH - pad * 2, visibleCount > 9);
                ctx.restore();

                const isPinned = focusedSlot === realIdx;
                const isWon = slot.done && Boolean(slot.prevState?.won || slot.env.getStateSummary().won);
                ctx.strokeStyle = isPinned
                  ? '#10b981'
                  : isWon
                    ? '#34d399'
                    : realIdx === leadIdx
                      ? '#22d3ee'
                      : slot.done
                        ? 'rgba(244, 63, 94, 0.25)'
                        : 'rgba(51, 65, 85, 0.6)';
                ctx.lineWidth = isPinned || isWon || realIdx === leadIdx ? 2.5 : 1;
                ctx.strokeRect(x + pad, y + pad, cellW - pad * 2, cellH - pad * 2);

                ctx.fillStyle = isWon ? 'rgba(6, 78, 59, 0.88)' : 'rgba(2, 6, 23, 0.72)';
                ctx.fillRect(x + pad + 2, y + pad + 2, isWon ? 58 : 46, 14);
                ctx.fillStyle = isWon ? '#6ee7b7' : realIdx === leadIdx ? '#67e8f9' : '#cbd5e1';
                ctx.font = '10px JetBrains Mono, monospace';
                ctx.fillText(
                  isWon ? `#${realIdx + 1} ${slot.score} ★` : `#${realIdx + 1} ${slot.score}`,
                  x + pad + 5,
                  y + pad + 12
                );
              }
            }
          }

          // Render Single Focus
          if (viewMode === 'single' && singleCanvasRef.current) {
            const canvas = singleCanvasRef.current;
            const ctx = canvas.getContext('2d');
            const slotIdx = focusedSlot ?? engine.getLeadSlotIndex();
            const slot = engine.slots[slotIdx] ?? engine.slots[0];
            if (ctx && slot) {
              slot.env.render(ctx, canvas.width, canvas.height, false);
            }
          }
        }

        // Throttled React HUD + Neural Graph refresh
        const hudInterval = headless ? 250 : 120;
        if (now - lastHud > hudInterval) {
          lastHud = now;
          const slotIdx = focusedSlot ?? engine.getLeadSlotIndex();
          if (!headless) {
            setNetSnapshot(engine.getActiveNetworkSnapshot(slotIdx));
          }
          if (engine.runtimeError) setCodeError(engine.runtimeError);
          setHudTick((t) => (t + 1) % 100000);
        }

        // Live throughput counter (steps/sec — handles >500ms multi-core generations cleanly!)
        const elapsedMs = now - lastThroughputTime;
        if (elapsedMs >= 500) {
          const deltaSteps = Math.max(0, engine.totalSteps - lastThroughputSteps);
          if (!running) {
            setStepsPerSec(0);
            lastThroughputSteps = engine.totalSteps;
            lastThroughputTime = now;
          } else if (deltaSteps > 0) {
            const sps = Math.round((deltaSteps * 1000) / elapsedMs);
            setStepsPerSec(sps);
            lastThroughputSteps = engine.totalSteps;
            lastThroughputTime = now;
          } else if (elapsedMs >= 4000) {
            setStepsPerSec(0);
            lastThroughputTime = now;
          }
        }
      }

      // Manual Play loop (also records human demonstrations for Imitation Learning / BC!)
      if (viewMode === 'manual' && manualEnvRef.current && manualCanvasRef.current) {
        const manualTps: Record<GameId, number> = {
          snake: 8,
          pacman: 8,
          billiard: 10,
          tetris: 10,
          pong: 44,
          pinball: 34,
        };
        manualAccum += (dt / 1000) * (manualTps[gameId] ?? 12);
        if (manualAccum >= 1) {
          manualAccum -= 1;
          const mEnv = manualEnvRef.current;
          if (!mEnv.isDone()) {
            const preObs = [...mEnv.getObservation()];
            const act = mEnv.mapKeyToAction?.(pressedKeysRef.current, lastKeyRef.current) ?? 0;
            lastKeyRef.current = null;
            mEnv.step(act);
            if (act >= 0 && demoSamplesRef.current.length < 2500) {
              demoSamplesRef.current.push({ obs: preObs, action: act });
              if (demoSamplesRef.current.length % 5 === 0) {
                setDemoCount(demoSamplesRef.current.length);
              }
            }
          }
          const ctx = manualCanvasRef.current.getContext('2d');
          if (ctx) {
            mEnv.render(ctx, manualCanvasRef.current.width, manualCanvasRef.current.height, false);
          }
          if (now - lastHud > 120) {
            lastHud = now;
            setDemoCount(demoSamplesRef.current.length);
            setHudTick((t) => (t + 1) % 100000);
          }
        }
      }

      rafId = requestAnimationFrame(frame);
    };

    rafId = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(rafId);
  }, [running, speed, headless, multiCore, viewMode, focusedSlot]);

  const archiveCurrentRun = () => {
    const engine = engineRef.current;
    if (!engine || engine.metrics.length < 3) return;
    setRunHistory((prev) => {
      const idx = prev.length % RUN_COLORS.length;
      const algLabel = engine.config.algorithm.toUpperCase();
      const popLabel = engine.config.algorithm === 'ga' ? ` P${engine.slots.length}` : '';
      const entry: SavedRunCurve = {
        id: `run-${Date.now()}`,
        label: `Run #${prev.length + 1} (${algLabel}${popLabel}, Max ${engine.bestScoreEver})`,
        color: RUN_COLORS[idx],
        points: [...engine.metrics],
      };
      return [...prev.slice(-3), entry];
    });
  };

  const applyCodeFiles = (nextFiles: AIBlueprintFiles = files) => {
    const engine = engineRef.current;
    if (!engine) return;
    const prevMetricsLen = engine.metrics.length;
    const prevBest = engine.bestScoreEver;
    const prevAlg = engine.config.algorithm;
    const prevPop = engine.slots.length;
    const prevPts = [...engine.metrics];

    const res = engine.applyBlueprint(nextFiles);
    if (res.error) {
      setCodeError(res.error);
      setStatusMsg(null);
    } else {
      setCodeError(null);
      setDirty(false);
      if (res.rebuilt && prevMetricsLen >= 3) {
        setRunHistory((prev) => {
          const entry: SavedRunCurve = {
            id: `run-${Date.now()}`,
            label: `Run #${prev.length + 1} (${prevAlg.toUpperCase()}${prevAlg === 'ga' ? ` P${prevPop}` : ''}, Max ${prevBest})`,
            color: RUN_COLORS[prev.length % RUN_COLORS.length],
            points: prevPts,
          };
          return [...prev.slice(-3), entry];
        });
      }
      setStatusMsg(
        res.rebuilt
          ? 'Architektur / Algorithmus geändert — alter Run im Chart archiviert, Netz neu aufgebaut!'
          : res.flushedBuffer
            ? 'Hot-Reload ✓ (DQN Replay Buffer geleert, damit alte Rewards das Netz nicht vergiften!)'
            : 'Hot-Reload erfolgreich — Gewichte blieben erhalten (Undo-Checkpoint gespeichert)!'
      );
      setNetSnapshot(engine.getActiveNetworkSnapshot());
      setHudTick((t) => t + 1);
    }
  };

  const handleVisualConfigChange = (nextCfg: ArchitectureConfig) => {
    const nextFiles: AIBlueprintFiles = {
      ...files,
      architectureJson: JSON.stringify(nextCfg, null, 2),
    };
    setFiles(nextFiles);
    applyCodeFiles(nextFiles);
  };

  const switchAlgorithm = (alg: AlgorithmType) => {
    if (alg === 'dqn') setUsedDqnOnce(true);
    const preset = alg === 'ga' ? game.defaultBlueprint : game.dqnBlueprint;
    setFiles(preset);
    setDirty(false);
    applyCodeFiles(preset);
  };

  const handleResetTraining = () => {
    archiveCurrentRun();
    engineRef.current?.rebuildAll();
    try {
      localStorage.removeItem(modelStorageKeyFor(gameId));
    } catch { /* ignore */ }
    setCodeError(null);
    setValResult(null);
    setStatusMsg('Vorheriger Run als Vergleichskurve gespeichert — Training sauber neu gestartet.');
    setHudTick((t) => t + 1);
  };

  const handleSaveCheckpoint = () => {
    const eng = engineRef.current;
    const model = eng?.exportModel();
    if (!eng || !model) return;
    const cp: SavedCheckpoint = {
      id: `cp-${Date.now()}`,
      label: `Score ${eng.bestScoreEver} · Gen ${eng.generation} (${eng.config.algorithm.toUpperCase()})`,
      savedAt: new Date().toLocaleTimeString('de-DE', { hour: '2-digit', minute: '2-digit' }),
      bestScore: eng.bestScoreEver,
      generation: eng.generation,
      files: { ...files },
      model,
    };
    const next = [cp, ...checkpoints].slice(0, 8);
    setCheckpoints(next);
    void idbSet(slotsStorageKeyFor(gameId), next);
    void idbSet(modelStorageKeyFor(gameId), model);
    try {
      localStorage.setItem(slotsStorageKeyFor(gameId), JSON.stringify(next));
      localStorage.setItem(modelStorageKeyFor(gameId), JSON.stringify(model));
    } catch { /* IndexedDB already persisted it safely! */ }
    setStatusMsg(`💾 Checkpoint gespeichert: ${cp.label}`);
  };

  const handleLoadCheckpoint = (cp: SavedCheckpoint) => {
    poolRef.current?.stop();
    setMultiCore(false);
    setFiles(cp.files);
    setDirty(false);
    applyCodeFiles(cp.files);
    if (engineRef.current) {
      const err = engineRef.current.importModel(cp.model);
      if (!err) {
        engineRef.current.generation = cp.generation;
        setAfterstateMode(engineRef.current.afterstateMode);
        setSelfPlay(engineRef.current.selfPlay);
        setStatusMsg(`📂 Checkpoint geladen: ${cp.label}`);
        setNetSnapshot(engineRef.current.getActiveNetworkSnapshot());
        setHudTick((t) => t + 1);
      } else {
        setCodeError(err);
      }
    }
  };

  const handleDeleteCheckpoint = (cpId: string) => {
    const next = checkpoints.filter((c) => c.id !== cpId);
    setCheckpoints(next);
    try {
      localStorage.setItem(slotsStorageKeyFor(gameId), JSON.stringify(next));
    } catch { /* ignore */ }
  };

  const handleRunValidationCheck = () => {
    const eng = engineRef.current;
    if (!eng) return;
    const res = eng.evaluateOnUnseenSeeds(5);
    setValResult({ ...res, trainBest: eng.bestScoreEver });
  };

  const handleUndoWeights = () => {
    const ok = engineRef.current?.restoreBackupWeights();
    if (ok) {
      setCodeError(null);
      setStatusMsg('Vorherige Checkpoint-Gewichte wiederhergestellt!');
      setHudTick((t) => t + 1);
    } else {
      setStatusMsg('Kein passender Gewichte-Checkpoint vorhanden.');
    }
  };

  const handleSingleStep = () => {
    setRunning(false);
    engineRef.current?.tick(1);
    setNetSnapshot(engineRef.current?.getActiveNetworkSnapshot() ?? null);
    setHudTick((t) => t + 1);
  };

  const handleExportModel = () => {
    const model = engineRef.current?.exportModel();
    if (!model) return;
    const blob = new Blob([JSON.stringify(model, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `neuroarcade-${model.gameId}-${model.algorithm}-g${model.generation}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportStandaloneCode = (exportLang: ExportLang) => {
    const eng = engineRef.current;
    const net = eng?.bestNet ?? eng?.slots[0]?.net;
    if (!net || !eng) return;
    const out = generateStandaloneCode(net, exportLang, {
      title: `${game.name}_score${eng.bestScoreEver}`,
      inputLabels: game.inputLabels,
      outputLabels: game.actionLabels,
      taskType: 'game',
    });
    triggerFileDownload(out.filename, out.code, out.mime);
    setStatusMsg(`Standalone-Code exportiert: ${out.filename} (0 Abhängigkeiten!)`);
  };

  const handleTrainBehaviorCloning = () => {
    const samples = demoSamplesRef.current;
    const eng = engineRef.current;
    if (!eng || samples.length < 20) {
      setBcResult('Spiele zuerst mindestens 20 Schritte selbst, damit Trainingsdaten vorliegen!');
      return;
    }
    const baseNet = (eng.bestNet ?? eng.slots[0]?.net)?.clone();
    if (!baseNet) return;

    const inputs = samples.map((s) => s.obs);
    const actions = samples.map((s) => s.action);
    let lastAcc = 0;
    let lastLoss = 0;
    // 45 supervised epochs with Adam Cross-Entropy (runs in ~100–250ms!)
    for (let ep = 0; ep < 45; ep++) {
      const r = baseNet.trainSupervisedBatch(inputs, actions, 0.01);
      lastAcc = r.accuracy;
      lastLoss = r.loss;
    }

    // Seed GA population (or DQN net) cleanly with BC-pretrained brain!
    eng.importModel({
      version: 1,
      gameId: game.id,
      algorithm: eng.config.algorithm,
      architecture: eng.config,
      weights: baseNet.serialize(),
      bestScore: eng.bestScoreEver,
      generation: eng.generation,
    });
    const msg = `BC-Vortraining fertig! ${(lastAcc * 100).toFixed(0)}% Trefferquote auf ${samples.length} Zügen (Loss ${lastLoss.toFixed(2)}) → KI-Population damit initialisiert!`;
    setBcResult(msg);
    setStatusMsg(msg);
    setViewMode('parallel');
    setRunning(true);
    setHudTick((x) => x + 1);
  };

  const handleImportModel = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as SerializedModel;
        const err = engineRef.current?.importModel(parsed) ?? 'Engine nicht bereit';
        if (err) {
          setCodeError(err);
        } else {
          setCodeError(null);
          setStatusMsg(`Modell geladen (Best Score: ${parsed.bestScore})!`);
          setHudTick((t) => t + 1);
        }
      } catch (ex) {
        setCodeError(`Import-Fehler: ${(ex as Error).message}`);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const engine = engineRef.current;
  const activeAlg: AlgorithmType = engine?.config.algorithm ?? 'ga';
  const leadIdx = engine?.getLeadSlotIndex() ?? 0;
  const leadSlot = engine?.slots[focusedSlot ?? leadIdx];

  return (
    <div className="bg-cyber-grid min-h-screen overflow-x-hidden pb-16 text-slate-100 md:pb-0">
      {/* Top Cyber-Lab Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-[#060913]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
          {/* Brand */}
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-violet-600 shadow-lg shadow-cyan-500/20">
              <Cpu className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">NeuroArcade</h1>
                <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300 ring-1 ring-cyan-500/30">
                  NN BUILDER LAB
                </span>
              </div>
              <p className="hidden text-[11px] text-slate-400 sm:block">{t.subtitle}</p>
            </div>
          </div>

          {/* 6-Game Selector Bar (shown in Arcade Sandbox mode, horizontally scrollable on mobile) */}
          {workspaceMode === 'games' && (
            <nav className="flex max-w-full flex-nowrap items-center gap-1.5 overflow-x-auto pb-0.5 sm:flex-wrap sm:overflow-visible sm:pb-0">
              {GAME_LIST.map((g) => {
                const active = g.id === gameId;
                return (
                  <button
                    key={g.id}
                    onClick={() => setGameId(g.id)}
                    className={`shrink-0 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                      active
                        ? 'bg-slate-800 text-white shadow ring-1 ring-cyan-400/60'
                        : 'bg-slate-900/70 text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
                    }`}
                  >
                    <span
                      className="mr-1.5 inline-block h-2 w-2 rounded-full"
                      style={{ backgroundColor: g.accent }}
                    />
                    {g.name}
                  </button>
                );
              })}
            </nav>
          )}

          {/* Algorithm + UI Mode + Language + KI-Guide + Save/Load */}
          <div className="flex items-center gap-2">
            {/* Progressive Disclosure: Einsteiger vs Pro */}
            <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 font-mono text-[11px]">
              <button
                onClick={() => {
                  setUiMode('beginner');
                  if (viewMode === 'hpo') setViewMode('parallel');
                  if (codeTab === 'agent.js') setCodeTab('reward.js');
                }}
                title="Aufgeräumte Ansicht für Einsteiger ohne Cockpit-Overload"
                className={`rounded-md px-2 py-1 font-medium transition ${
                  isBeginner ? 'bg-emerald-500/20 text-emerald-300' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {lang === 'de' ? 'Einsteiger' : 'Beginner'}
              </button>
              <button
                onClick={() => setUiMode('pro')}
                title="Alle Power-Tools (HPO-Tuner, Threads, Step-Limit, agent.js, alle GA-Parameter)"
                className={`rounded-md px-2 py-1 font-medium transition ${
                  !isBeginner ? 'bg-cyan-500/20 text-cyan-300' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Pro
              </button>
            </div>

            <button
              onClick={() => {
                const nextLang = lang === 'de' ? 'en' : 'de';
                setLang(nextLang);
                setFiles((prev) =>
                  localizeBlueprintFiles(
                    prev,
                    game.defaultBlueprint.rewardCode,
                    gameId,
                    game.name,
                    game.inputLabels,
                    nextLang
                  )
                );
              }}
              title="Sprache umschalten / Switch Language (DE / EN)"
              className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1.5 font-mono text-[11px] font-semibold text-slate-300 hover:border-cyan-500/40 hover:text-cyan-300"
            >
              <Globe className="h-3.5 w-3.5 text-cyan-400" />
              {lang.toUpperCase()}
            </button>

            <button
              onClick={() => {
                setGuideTab('basics');
                setGuideOpen(true);
              }}
              className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-cyan-500/20 to-violet-500/20 px-2.5 py-1.5 text-xs font-semibold text-cyan-200 ring-1 ring-cyan-500/40 transition hover:from-cyan-500/30 hover:to-violet-500/30"
            >
              <GraduationCap className="h-4 w-4 text-cyan-300" />
              {t.guideBtn}
            </button>

            <div className="flex items-center rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
              <InfoTip
                align="right"
                title={t.gaLabel}
                body="Darwin-Prinzip: 25–250 Gehirne spielen gleichzeitig. Die Besten vererben und mutieren ihre Gewichte. Ideal zum Einstieg & für Multi-Core!"
              >
                <button
                  onClick={() => switchAlgorithm('ga')}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    activeAlg === 'ga'
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {t.gaLabel}
                </button>
              </InfoTip>
              <InfoTip
                align="right"
                title={t.dqnLabel}
                body="Trainiert EIN Gehirn per Backpropagation (Adam) & Erfahrungsspeicher (Replay Buffer) — echte moderne Deep-Learning-Technik!"
                tip="Im KI-Guide unter '2. GA vs. DQN' findest du den genauen Vergleich."
              >
                <button
                  onClick={() => switchAlgorithm('dqn')}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    activeAlg === 'dqn'
                      ? 'bg-violet-500/25 text-violet-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {t.dqnLabel}
                </button>
              </InfoTip>
            </div>

            <button
              onClick={handleSaveCheckpoint}
              title="Aktuelles Netz + alle Code-Dateien dauerhaft als Checkpoint speichern (überlebt Reloads & Neustarts!)"
              className="flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1.5 font-mono text-[11px] font-semibold text-emerald-300 hover:bg-emerald-500/25"
            >
              <Save className="h-3.5 w-3.5" />
              {lang === 'de' ? 'Speichern' : 'Save'}
            </button>
            <button
              onClick={handleExportModel}
              title={t.exportTitle}
              className="rounded-lg border border-slate-800 bg-slate-900 p-2 text-slate-300 hover:border-cyan-500/40 hover:text-cyan-300"
            >
              <Download className="h-4 w-4" />
            </button>
            {!isBeginner && workspaceMode === 'games' && (
              <div
                className="flex items-center rounded-lg border border-slate-800 bg-slate-900 p-0.5 font-mono text-[10px]"
                title="Standalone Zero-Dependency Code exportieren (JavaScript, Python oder C/Arduino)"
              >
                {(['js', 'py', 'c'] as ExportLang[]).map((l) => (
                  <button
                    key={l}
                    onClick={() => handleExportStandaloneCode(l)}
                    className="rounded px-1.5 py-1 font-semibold uppercase text-emerald-300 hover:bg-emerald-500/15"
                  >
                    .{l === 'c' ? 'h' : l}
                  </button>
                ))}
              </div>
            )}
            <button
              onClick={() => fileInputRef.current?.click()}
              title="Trainiertes Modell importieren"
              className="rounded-lg border border-slate-800 bg-slate-900 p-2 text-slate-300 hover:border-cyan-500/40 hover:text-cyan-300"
            >
              <Upload className="h-4 w-4" />
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".json"
              onChange={handleImportModel}
              className="hidden"
            />
          </div>
        </div>
      </header>

      {/* Body Shell: Collapsible Left Navigation Sidebar + Main Workspace */}
      <div className="mx-auto flex max-w-[1760px]">
        <aside
          className={`sticky top-[57px] hidden h-[calc(100vh-57px)] shrink-0 flex-col justify-between border-r border-slate-800/80 bg-[#060a14]/90 p-2.5 transition-all md:flex ${
            sidebarOpen ? 'w-52' : 'w-14'
          }`}
        >
          <div className="space-y-1.5">
            <button
              onClick={() => setSidebarOpen((o) => !o)}
              title={sidebarOpen ? 'Seitenleiste einklappen' : 'Seitenleiste ausklappen'}
              className="mb-2 flex w-full items-center justify-between rounded-lg px-2 py-1.5 font-mono text-[11px] uppercase tracking-wider text-slate-500 hover:bg-slate-900 hover:text-slate-200"
            >
              {sidebarOpen && <span>Navigation</span>}
              {sidebarOpen ? (
                <PanelLeftClose className="h-4 w-4 shrink-0" />
              ) : (
                <PanelLeftOpen className="mx-auto h-4 w-4 shrink-0" />
              )}
            </button>

            <button
              onClick={() => {
                poolRef.current?.stop();
                setMultiCore(false);
                setRunning(false);
                setWorkspaceMode('campaign');
              }}
              title="Geführte Kampagne & Fix-the-AI-Missionen für Einsteiger"
              className={`flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-xs font-semibold transition ${
                workspaceMode === 'campaign'
                  ? 'bg-gradient-to-r from-amber-500/20 to-emerald-500/15 text-amber-200 ring-1 ring-amber-500/40'
                  : 'text-slate-400 hover:bg-slate-900 hover:text-slate-100'
              }`}
            >
              <Compass className="h-4 w-4 shrink-0 text-amber-400" />
              {sidebarOpen && (
                <div className="flex flex-1 items-center justify-between">
                  <span>{t.navCampaign}</span>
                  <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                    {Math.min(6, solvedMissions.length + completedStages.length)}/6
                  </span>
                </div>
              )}
            </button>

            <button
              onClick={() => setWorkspaceMode('games')}
              title="Freie 6-Spiele Arcade Sandbox (Neuroevolution & Deep RL)"
              className={`flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-xs font-semibold transition ${
                workspaceMode === 'games'
                  ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                  : 'text-slate-400 hover:bg-slate-900 hover:text-slate-100'
              }`}
            >
              <Gamepad2 className="h-4 w-4 shrink-0 text-cyan-400" />
              {sidebarOpen && <span>{t.navSandbox}</span>}
            </button>

            <button
              onClick={() => {
                poolRef.current?.stop();
                setMultiCore(false);
                setRunning(false);
                setWorkspaceMode('datalab');
              }}
              title="Universelles Daten-Lab: 2D-Sandbox, echte CSV-Daten & Externe WebSocket-Bridge"
              className={`flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-xs font-semibold transition ${
                workspaceMode === 'datalab'
                  ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40'
                  : 'text-slate-400 hover:bg-slate-900 hover:text-slate-100'
              }`}
            >
              <Database className="h-4 w-4 shrink-0 text-emerald-400" />
              {sidebarOpen && <span>{t.navDataLab}</span>}
            </button>
          </div>

          <div className="space-y-1.5 border-t border-slate-800/80 pt-2.5">
            <button
              onClick={() => {
                setGuideTab('basics');
                setGuideOpen(true);
              }}
              title="KI-Guide 2.0 (Interaktive Neuron-Demo & Glossar)"
              className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-xs font-medium text-slate-400 transition hover:bg-slate-900 hover:text-cyan-200"
            >
              <GraduationCap className="h-4 w-4 shrink-0 text-violet-400" />
              {sidebarOpen && <span>{t.navGuide}</span>}
            </button>
          </div>
        </aside>

        <div className="min-w-0 flex-1">
          {/* Main Workspace: Guided 6-Stage Campaign OR Universal Data-Lab OR 6-Game Arcade Sandbox */}
          {workspaceMode === 'campaign' ? (
            <CampaignView
              solvedMissionIds={solvedMissions}
              completedStages={completedStages}
              lang={lang}
              onCompleteStage={markStageDone}
              onOpenNeuronDemo={() => {
                setGuideTab('basics');
                setGuideOpen(true);
              }}
              onStartMission={handleStartMission}
              onOpenDataLab={() => setWorkspaceMode('datalab')}
            />
          ) : workspaceMode === 'datalab' ? (
            <main className="mx-auto max-w-[1680px] p-4">
              <DataLab lang={lang} onCompleteCsvTask={() => markStageDone('stage-datalab')} />
            </main>
          ) : (
            <main className="mx-auto grid max-w-[1680px] grid-cols-1 gap-4 p-4 xl:grid-cols-12">
        {/* LEFT COLUMN (7/12): Controls, Game Arena, Telemetry, Guided Coach */}
        <section className="space-y-3 xl:col-span-7">
          {/* Transport & View Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-800/80 bg-[#080d1a] px-3 py-2.5">
            {/* View Mode Tabs */}
            <div className="flex flex-wrap items-center gap-1">
              {(
                [
                  { id: 'parallel', label: t.viewParallel, icon: Grid2x2 },
                  { id: 'single', label: t.viewSingle, icon: Eye },
                  { id: 'replay', label: `${t.viewReplay} (${engine?.replays.length ?? 0})`, icon: Flag },
                  ...(!isBeginner ? [{ id: 'hpo' as const, label: t.viewHpo, icon: Sparkles }] : []),
                  { id: 'manual', label: t.viewManual, icon: Gamepad2 },
                ] as const
              ).map((m) => {
                const Icon = m.icon;
                const active = viewMode === m.id;
                return (
                  <button
                    key={m.id}
                    onClick={() => {
                      setViewMode(m.id);
                      if (m.id === 'replay') setUsedReplayOnce(true);
                    }}
                    className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                      active
                        ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                        : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {m.label}
                  </button>
                );
              })}
            </div>

            {/* Playback & Speed Controls */}
            {viewMode !== 'replay' && viewMode !== 'manual' && viewMode !== 'hpo' && (
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => setRunning((r) => !r)}
                  className={`flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 text-xs font-semibold transition ${
                    running
                      ? 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40 hover:bg-amber-500/30'
                      : 'bg-emerald-500 text-slate-950 hover:bg-emerald-400'
                  }`}
                >
                  {running ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {running ? 'Pause' : 'Start'}
                </button>
                <button
                  onClick={handleSingleStep}
                  title="1 Einzelschritt (Debugger)"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-900 text-slate-300 hover:text-white"
                >
                  <StepForward className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={handleResetTraining}
                  title="Training neu starten (speichert aktuellen Run als Vergleichskurve)"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-900 text-slate-300 hover:text-white"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
                {!isBeginner && activeAlg === 'ga' && !multiCore && (
                  <button
                    onClick={() => {
                      engineRef.current?.forceFinishGeneration();
                      setHudTick((t) => t + 1);
                    }}
                    title="Aktuelle Generation sofort beenden & weiterentwickeln (falls 1 Agent bei Limit ∞ festhängt)"
                    className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-900 text-slate-300 hover:text-cyan-300"
                  >
                    <FastForward className="h-3.5 w-3.5" />
                  </button>
                )}
                <button
                  onClick={handleRunValidationCheck}
                  title="Testet dein bestes Netz auf 5 völlig unbekannten Seeds (Overfitting-Check!)"
                  className="flex h-8 shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border border-violet-500/35 bg-violet-500/10 px-2.5 font-mono text-[11px] text-violet-300 hover:bg-violet-500/20"
                >
                  <FlaskConical className="h-3.5 w-3.5" />
                  {t.testSeeds}
                </button>
                {!isBeginner && (
                  <button
                    onClick={handleUndoWeights}
                    title="Letzte Gewichte vor Hot-Reload wiederherstellen"
                    className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-900 text-slate-400 hover:text-amber-300"
                  >
                    <Undo2 className="h-3.5 w-3.5" />
                  </button>
                )}

                <div className="flex h-8 shrink-0 items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-1.5">
                  <Zap className="h-3.5 w-3.5 text-amber-400" />
                  {[
                    { val: 1, label: '1×' },
                    { val: 5, label: '5×' },
                    { val: 20, label: '20×' },
                    { val: 100, label: '100×' },
                    { val: -1, label: 'MAX' },
                  ].map((sp) => (
                    <button
                      key={sp.val}
                      onClick={() => setSpeed(sp.val)}
                      className={`whitespace-nowrap rounded px-1.5 py-0.5 font-mono text-[11px] transition ${
                        speed === sp.val
                          ? sp.val === -1
                            ? 'bg-rose-500/25 text-rose-300 ring-1 ring-rose-500/40'
                            : 'bg-amber-500/25 text-amber-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {sp.label}
                    </button>
                  ))}
                </div>
                {!isBeginner && (
                  <>
                    <select
                      value={maxSteps ?? 0}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        const next = v === 0 ? null : v;
                        setMaxSteps(next);
                        if (engineRef.current) {
                          engineRef.current.maxStepsPerRun = next;
                        }
                      }}
                      title="Optionales Schritt-Limit pro Runde (∞ = komplett endlos / kein künstliches Cap)"
                      className="h-8 shrink-0 whitespace-nowrap rounded-lg border border-slate-800 bg-slate-950 px-2 font-mono text-[11px] text-slate-300"
                    >
                      <option value={0}>{t.limitEndless}</option>
                      <option value={2000}>Limit: 2.000 Steps</option>
                      <option value={5000}>Limit: 5.000 Steps</option>
                      <option value={15000}>Limit: 15.000 Steps</option>
                    </select>
                    <button
                      onClick={() => setHeadless((h) => !h)}
                      title="Grafik pausieren für maximalen 1-Thread-Durchsatz"
                      className={`flex h-8 shrink-0 items-center whitespace-nowrap rounded-lg px-2.5 font-mono text-[11px] transition ${
                        headless
                          ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                          : 'border border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {headless ? t.headlessOn : t.headlessOff}
                    </button>
                  </>
                )}
                {activeAlg === 'ga' && (
                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      onClick={() => {
                        setMultiCore((m) => !m);
                        setRunning(true);
                      }}
                      title={`Trainiert parallel auf ${workerThreads} CPU-Threads (Web Workers)`}
                      className={`flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 font-mono text-[11px] font-semibold transition ${
                        multiCore
                          ? 'bg-gradient-to-r from-cyan-500 to-emerald-500 text-slate-950 shadow-lg shadow-cyan-500/25'
                          : 'border border-cyan-500/35 bg-cyan-500/10 text-cyan-300 hover:bg-cyan-500/20'
                      }`}
                    >
                      <Cpu className="h-3.5 w-3.5" />
                      {multiCore ? `${t.multiCoreOn} (${workerThreads}T)` : `${t.multiCoreOff} (${workerThreads}T)`}
                    </button>
                    {!isBeginner && (
                      <select
                        value={workerThreads}
                        disabled={multiCore}
                        onChange={(e) => setWorkerThreads(Number(e.target.value))}
                        title={`CPU-Threads für Multi-Core & HPO (erkannt: ${hwThreads} Threads)`}
                        className="h-8 shrink-0 rounded-lg border border-slate-800 bg-slate-950 px-1.5 font-mono text-[11px] text-slate-300 disabled:opacity-50"
                      >
                        {Array.from(
                          new Set([1, 2, 4, 6, 8, Math.max(1, hwThreads - 1), hwThreads].filter((n) => n <= hwThreads))
                        )
                          .sort((a, b) => a - b)
                          .map((n) => (
                            <option key={n} value={n}>
                              {n}T{n === getDefaultWorkerCount() ? ` (${t.autoThreads})` : ''}
                            </option>
                          ))}
                      </select>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Live Telemetry Strip */}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] px-3 py-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">
                {activeAlg === 'ga' ? 'Generation' : 'Episode'}
              </div>
              <div className="font-mono text-lg font-bold text-cyan-300">
                {activeAlg === 'ga' ? engine?.generation ?? 1 : engine?.episode ?? 1}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] px-3 py-2">
              <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-500">
                <span className="flex items-center gap-1">
                  <Trophy className="h-3 w-3 text-amber-400" /> Best / Ø-Score
                </span>
                <InfoTip
                  align="left"
                  title="Best-Score vs. Durchschnitts-Score (Ø)"
                  body="Zeigt deinen Allzeit-Rekord und den Ø-Score der letzten Generation. Ideal liegt Ø bei ca. 35–75 % vom Gen-Best."
                  tip="Ø ≈ Best = zu wenig Vielfalt (Mutation hoch / Turnier runter). Ø winzig vs. Best = Mutation zu stark oder Glücks-Seed (Mutation runter + Test-Seeds prüfen)."
                />
              </div>
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-mono text-lg font-bold text-emerald-300">
                  {engine?.bestScoreEver ?? 0}
                </span>
                {activeAlg === 'ga' && (
                  <span className="font-mono text-xs text-slate-400">
                    Ø{' '}
                    <strong className="text-cyan-300">
                      {engine && engine.metrics.length > 0 ? engine.lastGenAvgScore : '—'}
                    </strong>
                    {engine && engine.metrics.length > 0 && engine.lastGenBestScore >= 4 && (
                      <span
                        className={`ml-1.5 rounded px-1 py-0.5 text-[9.5px] ${
                          engine.lastGenAvgScore / engine.lastGenBestScore > 0.85
                            ? 'bg-amber-500/20 text-amber-300'
                            : engine.lastGenAvgScore / engine.lastGenBestScore < 0.25
                              ? 'bg-rose-500/20 text-rose-300'
                              : 'bg-emerald-500/15 text-emerald-300'
                        }`}
                      >
                        {engine.lastGenAvgScore / engine.lastGenBestScore > 0.85
                          ? 'zu eng'
                          : engine.lastGenAvgScore / engine.lastGenBestScore < 0.25
                            ? 'zu weit'
                            : 'gesund'}
                      </span>
                    )}
                  </span>
                )}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] px-3 py-2">
              <div className="flex items-center gap-1 text-[10px] uppercase tracking-wider text-slate-500">
                <Activity className="h-3 w-3 text-violet-400" />
                {activeAlg === 'ga' ? 'Aktiv / Pop' : 'Epsilon / Loss'}
              </div>
              <div className="font-mono text-lg font-bold text-violet-300">
                {activeAlg === 'ga'
                  ? `${engine?.getAliveCount() ?? 0} / ${engine?.slots.length ?? 0}`
                  : `${((engine?.epsilon ?? 1) * 100).toFixed(0)}%`}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] px-3 py-2">
              <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-500">
                <span>Schritte / Speed</span>
                <span className="font-mono text-amber-400">
                  {stepsPerSec.toLocaleString('de-DE')}/s
                </span>
              </div>
              <div className="font-mono text-lg font-bold text-slate-200">
                {(engine?.totalSteps ?? 0).toLocaleString('de-DE')}
              </div>
            </div>
          </div>

          {/* Live Plain-Language AI Narrator + Beginner Quick-Start Strip */}
          {(() => {
            const eng = engine;
            let badge = '💡 Bereit';
            let tone = 'border-cyan-500/25 bg-cyan-950/15 text-cyan-200';
            let text = isBeginner
              ? 'Neu bei KI? Klick einfach auf „Start“ und beobachte, wie die Gehirne rechts aufleuchten — oder teste die interaktive Neuron-Demo im KI-Guide!'
              : 'Training bereit — drücke Start (oder Multi-Core für maximale Geschwindigkeit).';
            if (eng && running) {
              if (eng.bestScoreEver >= 200 && gameId === 'snake') {
                badge = '🏆 Meister-Niveau';
                tone = 'border-emerald-500/35 bg-emerald-950/20 text-emerald-200';
                text = `Stark! Rekord ${eng.bestScoreEver} erreicht. Tipp: Prüfe Generalisierung mit „Test-Seeds“ oder probiere oben das „Daten-Lab (CSV)“ für echte Daten!`;
              } else if (eng.stagnationGens >= 15) {
                badge = '🟡 Plateau erkannt';
                tone = 'border-amber-500/35 bg-amber-950/20 text-amber-200';
                text = `Seit ${eng.stagnationGens} Generationen kein neuer Rekord — schalte rechts Auto-Tune ein oder schau in den Spickzettel im KI-Guide.`;
              } else if (eng.generation <= 3) {
                badge = '🌱 Zufalls-Start';
                tone = 'border-cyan-500/25 bg-cyan-950/15 text-cyan-200';
                text = 'Am Anfang probieren alle KIs zufällig aus — die Besten überleben und vererben ihre Gewichte an die nächste Generation.';
              } else {
                badge = '🟢 KI lernt aktiv';
                tone = 'border-emerald-500/25 bg-emerald-950/15 text-emerald-200';
                text = `Generation ${eng.generation} läuft (Rekord: ${eng.bestScoreEver}). Klick ein beliebiges Spielfeld doppelt an, um ins Gehirn dieses Agents zu zoomen!`;
              }
            }
            return (
              <div className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-2 text-xs ${tone}`}>
                <div className="flex items-center gap-2">
                  <span className="shrink-0 font-semibold">{badge}:</span>
                  <span className="text-slate-200">{text}</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    onClick={() => {
                      setGuideTab('basics');
                      setGuideOpen(true);
                    }}
                    className="rounded-md border border-cyan-500/30 bg-slate-950/70 px-2 py-0.5 text-[11px] text-cyan-200 hover:bg-cyan-500/20"
                  >
                    {t.neuronDemoBtn}
                  </button>
                  <button
                    onClick={() => {
                      setGuideTab('glossary');
                      setGuideOpen(true);
                    }}
                    className="rounded-md border border-slate-700 bg-slate-950/70 px-2 py-0.5 text-[11px] text-slate-300 hover:text-white"
                  >
                    {t.glossaryBtn}
                  </button>
                </div>
              </div>
            );
          })()}

          {/* Saved Checkpoints Strip (persistent per game across reloads!) */}
          {checkpoints.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-emerald-500/25 bg-emerald-950/15 px-3 py-2 text-xs">
              <span className="mr-1 font-mono text-[10.5px] font-semibold uppercase text-emerald-400">
                {t.savedAis} ({checkpoints.length}):
              </span>
              {checkpoints.map((cp) => (
                <div
                  key={cp.id}
                  className="inline-flex items-center overflow-hidden rounded-lg border border-slate-700 bg-slate-900 font-mono text-[10.5px]"
                >
                  <button
                    onClick={() => handleLoadCheckpoint(cp)}
                    title={`Laden (gespeichert um ${cp.savedAt})`}
                    className="px-2 py-1 text-slate-200 hover:bg-emerald-500/20 hover:text-emerald-200"
                  >
                    {cp.label}
                  </button>
                  <button
                    onClick={() => handleDeleteCheckpoint(cp.id)}
                    title="Checkpoint löschen"
                    className="border-l border-slate-800 px-1.5 py-1 text-slate-500 hover:bg-rose-500/20 hover:text-rose-300"
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Validation Test-Seed Result Banner */}
          {valResult && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-violet-500/35 bg-violet-950/25 px-3.5 py-2 text-xs">
              <div className="flex items-center gap-2">
                <FlaskConical className="h-4 w-4 text-violet-300" />
                <span className="text-slate-200">
                  <strong>Generalisierungs-Test (5 unbekannte Seeds):</strong>{' '}
                  <span className="font-mono text-emerald-300">Ø {valResult.avgScore}</span>{' '}
                  <span className="font-mono text-slate-400">
                    (Min {valResult.minScore} / Max {valResult.maxScore})
                  </span>{' '}
                  vs. Train-Best <span className="font-mono text-cyan-300">{valResult.trainBest}</span>
                </span>
              </div>
              <button
                onClick={() => setValResult(null)}
                className="text-[11px] text-slate-400 hover:text-white"
              >
                Schließen
              </button>
            </div>
          )}

          {/* Main Viewport */}
          {viewMode === 'parallel' && (
            <div className="overflow-hidden rounded-2xl border border-slate-800/80 bg-[#050811] p-2">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-slate-400">
                <span>
                  <strong className="text-white">{game.name}</strong> —{' '}
                  {(engine?.slots.length ?? 0) > 36
                    ? `Zeige 36 von ${engine?.slots.length} Agents · `
                    : ''}
                  Klick = Netz inspizieren, Doppelklick = Fokus
                </span>
                <div className="flex flex-wrap items-center gap-2 font-mono">
                  {game.supportsSelfPlay && (
                    <div
                      className="flex items-center rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[10.5px]"
                      title="Gegner-Modus: Bot-Skript oder Hall-of-Fame Self-Play (dein eigener Champion spielt rechts!)"
                    >
                      <button
                        onClick={() => {
                          setSelfPlay(false);
                          engineRef.current?.setSelfPlay(false);
                          setHudTick((t) => t + 1);
                        }}
                        className={`rounded px-2 py-0.5 transition ${
                          !selfPlay
                            ? 'bg-slate-800 text-slate-200'
                            : 'text-slate-500 hover:text-slate-300'
                        }`}
                      >
                        🤖 Bot
                      </button>
                      <button
                        onClick={() => {
                          setSelfPlay(true);
                          engineRef.current?.setSelfPlay(true);
                          setStatusMsg('Hall-of-Fame Self-Play aktiviert — dein Champion spielt jetzt rechts gegen sich selbst!');
                          setHudTick((t) => t + 1);
                        }}
                        className={`rounded px-2 py-0.5 font-semibold transition ${
                          selfPlay
                            ? 'bg-fuchsia-500/25 text-fuchsia-300 ring-1 ring-fuchsia-500/40'
                            : 'text-slate-500 hover:text-fuchsia-300'
                        }`}
                      >
                        🧠 Self-Play
                      </button>
                    </div>
                  )}
                  {game.supportsAfterstate && (
                    <div
                      className="flex items-center rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[10.5px]"
                      title="Action-Space: Raw (einzelne Tasten) vs. Afterstate (Value Network bewertet alle legalen End-Platzierungen!)"
                    >
                      <button
                        onClick={() => {
                          setAfterstateMode(false);
                          engineRef.current?.setAfterstateMode(false);
                          setHudTick((t) => t + 1);
                        }}
                        className={`rounded px-2 py-0.5 transition ${
                          !afterstateMode
                            ? 'bg-slate-800 text-slate-200'
                            : 'text-slate-500 hover:text-slate-300'
                        }`}
                      >
                        🎮 Raw
                      </button>
                      <button
                        onClick={() => {
                          setAfterstateMode(true);
                          engineRef.current?.setAfterstateMode(true);
                          setStatusMsg('Afterstate Value-Network aktiviert — dein Netz bewertet jetzt alle legalen End-Platzierungen!');
                          setHudTick((t) => t + 1);
                        }}
                        className={`rounded px-2 py-0.5 font-semibold transition ${
                          afterstateMode
                            ? 'bg-violet-500/25 text-violet-300 ring-1 ring-violet-500/40'
                            : 'text-slate-500 hover:text-violet-300'
                        }`}
                      >
                        🧠 Afterstate
                      </button>
                    </div>
                  )}
                  {game.engineeredSensorIndices && game.engineeredSensorIndices.length > 0 && (() => {
                    const engIdx = game.engineeredSensorIndices;
                    const mask = engine?.sensorMask ?? [];
                    const engineeredOn = engIdx.some((i) => mask[i] !== false);
                    return (
                      <button
                        onClick={() => {
                          if (!engineRef.current) return;
                          const nextVal = !engineeredOn;
                          engineRef.current.sensorMask = engineRef.current.sensorMask.map((v, i) =>
                            engIdx.includes(i) ? nextVal : v
                          );
                          setStatusMsg(
                            nextVal
                              ? `Engineered Sensoren EIN (${engIdx.length} Profi-Features aktiv)`
                              : `Raw-Sensor-Test: ${engIdx.length} Engineered-Sensoren abgeklebt — vergleiche live den Effekt von Feature Engineering!`
                          );
                          setHudTick((t) => t + 1);
                        }}
                        title="Didaktik-Vergleich: Schaltet die programmierten Profi-Sensoren (z. B. BFS Flood-Fill / Schwanz / Aufprallpunkt) live AN oder AUS!"
                        className={`rounded-lg border px-2 py-0.5 text-[10.5px] font-semibold transition ${
                          engineeredOn
                            ? 'border-cyan-500/35 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25'
                            : 'border-amber-500/45 bg-amber-500/20 text-amber-200 hover:bg-amber-500/30'
                        }`}
                      >
                        {engineeredOn ? '🔬 Sensoren: Engineered' : '🔬 Sensoren: Raw Only'}
                      </button>
                    );
                  })()}
                  <span className="text-cyan-400">
                    Fokus: {focusedSlot !== null ? `Agent #${focusedSlot + 1} (gepinnt)` : `Auto-Leader #${leadIdx + 1}`} (Score {leadSlot?.score ?? 0})
                  </span>
                  {focusedSlot !== null && (
                    <button
                      onClick={() => setFocusedSlot(null)}
                      className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-200 hover:bg-slate-700"
                    >
                      Auto-Leader
                    </button>
                  )}
                </div>
              </div>
              <canvas
                ref={parallelCanvasRef}
                width={860}
                height={520}
                onClick={(e) => {
                  const eng = engineRef.current;
                  const canvas = parallelCanvasRef.current;
                  if (!eng || !canvas) return;
                  const rect = canvas.getBoundingClientRect();
                  const visible = visibleSlotsRef.current;
                  const count = visible.length || Math.min(36, eng.slots.length);
                  const cols = Math.ceil(Math.sqrt(count));
                  const rows = Math.ceil(count / cols);
                  const col = Math.floor(((e.clientX - rect.left) / rect.width) * cols);
                  const row = Math.floor(((e.clientY - rect.top) / rect.height) * rows);
                  const cellIdx = row * cols + col;
                  const realIdx = visible[cellIdx] ?? cellIdx;
                  if (realIdx >= 0 && realIdx < eng.slots.length) {
                    setFocusedSlot(realIdx);
                    setNetSnapshot(eng.getActiveNetworkSnapshot(realIdx));
                  }
                }}
                onDoubleClick={(e) => {
                  const eng = engineRef.current;
                  const canvas = parallelCanvasRef.current;
                  if (!eng || !canvas) return;
                  const rect = canvas.getBoundingClientRect();
                  const visible = visibleSlotsRef.current;
                  const count = visible.length || Math.min(36, eng.slots.length);
                  const cols = Math.ceil(Math.sqrt(count));
                  const rows = Math.ceil(count / cols);
                  const col = Math.floor(((e.clientX - rect.left) / rect.width) * cols);
                  const row = Math.floor(((e.clientY - rect.top) / rect.height) * rows);
                  const cellIdx = row * cols + col;
                  const realIdx = visible[cellIdx] ?? cellIdx;
                  if (realIdx >= 0 && realIdx < eng.slots.length) {
                    setFocusedSlot(realIdx);
                    setViewMode('single');
                  }
                }}
                className="w-full cursor-pointer rounded-xl bg-[#050811]"
              />
            </div>
          )}

          {viewMode === 'single' && (
            <div className="space-y-3 rounded-2xl border border-slate-800/80 bg-[#080d1a] p-3">
              {/* Agent Selector Bar */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-slate-400">Agent wählen:</span>
                  <button
                    onClick={() => setFocusedSlot(null)}
                    className={`rounded-lg px-2 py-1 font-mono text-[11px] transition ${
                      focusedSlot === null
                        ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                        : 'bg-slate-900 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Auto-Leader (#{leadIdx + 1})
                  </button>
                  <button
                    onClick={() => {
                      const total = engine?.slots.length ?? 1;
                      const cur = focusedSlot ?? leadIdx;
                      setFocusedSlot((cur - 1 + total) % total);
                    }}
                    className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-300 hover:text-white"
                    title="Vorheriger Agent"
                  >
                    ◀
                  </button>
                  <select
                    value={focusedSlot ?? -1}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setFocusedSlot(v < 0 ? null : v);
                    }}
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-200"
                  >
                    <option value={-1}>Auto-Leader (#{leadIdx + 1})</option>
                    {(engine?.slots ?? []).map((s, idx) => (
                      <option key={idx} value={idx}>
                        Agent #{idx + 1} · Score {s.score} · Fit {s.fitness.toFixed(1)} {s.done ? '(tot)' : '(aktiv)'}
                      </option>
                    ))}
                  </select>
                  <button
                    onClick={() => {
                      const total = engine?.slots.length ?? 1;
                      const cur = focusedSlot ?? leadIdx;
                      setFocusedSlot((cur + 1) % total);
                    }}
                    className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-300 hover:text-white"
                    title="Nächster Agent"
                  >
                    ▶
                  </button>
                </div>
                <span className="font-mono text-[11px] text-slate-400">
                  Score: <strong className="text-emerald-300">{leadSlot?.score ?? 0}</strong> · Fitness:{' '}
                  <strong className="text-cyan-300">{(leadSlot?.fitness ?? 0).toFixed(1)}</strong>
                </span>
              </div>

              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-slate-800 bg-[#050811] p-2">
                  <canvas
                    ref={singleCanvasRef}
                    width={gameId === 'pinball' ? 240 : 360}
                    height={gameId === 'pinball' ? 460 : 320}
                    className={
                      gameId === 'pinball'
                        ? 'max-h-[460px] w-auto rounded-lg object-contain'
                        : 'max-h-[320px] w-full rounded-lg object-contain'
                    }
                  />
                  <button
                    onClick={() => {
                      const next = !probeMode;
                      setProbeMode(next);
                      if (next) {
                        setRunning(false);
                        setProbeObs([...(leadSlot?.lastObs ?? game.inputLabels.map(() => 0))]);
                      }
                    }}
                    className={`w-full rounded-lg px-2.5 py-1.5 font-mono text-[11px] font-semibold transition ${
                      probeMode
                        ? 'bg-amber-500/25 text-amber-200 ring-1 ring-amber-400/50'
                        : 'border border-slate-800 bg-slate-900 text-slate-300 hover:border-cyan-500/40 hover:text-cyan-300'
                    }`}
                  >
                    {probeMode
                      ? 'Was-wäre-wenn? Sensor-Probing: AN (Pausiert)'
                      : 'Was-wäre-wenn? Sensor-Override-Slider öffnen'}
                  </button>
                </div>
                <NeuralGraph
                  snapshot={
                    probeMode && leadSlot && probeObs.length === game.inputLabels.length
                      ? (() => {
                          leadSlot.net.forwardRaw(probeObs);
                          return leadSlot.net.getSnapshot();
                        })()
                      : netSnapshot
                  }
                  inputLabels={game.inputLabels}
                  actionLabels={game.actionLabels}
                  onComputeSaliency={(outIdx) => {
                    if (!leadSlot) return null;
                    const inp =
                      probeMode && probeObs.length === game.inputLabels.length
                        ? probeObs
                        : engine?.applyMask(leadSlot.lastObs) ?? leadSlot.lastObs;
                    return leadSlot.net.computeInputSaliency(inp, outIdx);
                  }}
                />
              </div>

              {/* Interactive What-If Sensor Override Sliders */}
              {probeMode && (
                <div className="rounded-xl border border-amber-500/35 bg-amber-950/15 p-3">
                  <div className="mb-2 flex items-center justify-between text-xs">
                    <span className="font-mono font-semibold text-amber-300">
                      Was-wäre-wenn? Ziehe Sensoren manuell & beobachte, wie das Netz reagiert!
                    </span>
                    <button
                      onClick={() =>
                        setProbeObs([...(leadSlot?.lastObs ?? game.inputLabels.map(() => 0))])
                      }
                      className="rounded bg-slate-900 px-2 py-0.5 font-mono text-[10.5px] text-slate-300 hover:text-white"
                    >
                      Echte Werte laden
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                    {game.inputLabels.map((lbl, idx) => (
                      <label key={idx} className="space-y-0.5 text-[11px]">
                        <div className="flex justify-between font-mono text-slate-300">
                          <span className="truncate">{lbl}</span>
                          <span className="text-amber-300">
                            {(probeObs[idx] ?? 0).toFixed(2)}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={-1}
                          max={1}
                          step={0.05}
                          value={probeObs[idx] ?? 0}
                          onChange={(e) => {
                            const val = Number(e.target.value);
                            setProbeObs((prev) => {
                              const copy = [...prev];
                              copy[idx] = val;
                              return copy;
                            });
                          }}
                          className="w-full accent-amber-400"
                        />
                      </label>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {viewMode === 'replay' && (
            <ReplayRace game={game} replays={engine?.replays ?? []} />
          )}

          {viewMode === 'hpo' && (
            <HPOLab
              game={game}
              currentFiles={files}
              baseConfig={parsedArch ?? engine?.config ?? JSON.parse(game.defaultBlueprint.architectureJson)}
              sensorMask={engine?.sensorMask ?? game.inputLabels.map(() => true)}
              workerThreads={workerThreads}
              lang={lang}
              onApplyWinner={(winnerCfg, weights, bestScore) => {
                const nextFiles: AIBlueprintFiles = {
                  ...files,
                  architectureJson: JSON.stringify(winnerCfg, null, 2),
                };
                setFiles(nextFiles);
                applyCodeFiles(nextFiles);
                if (weights && engineRef.current) {
                  engineRef.current.importModel({
                    version: 1,
                    gameId: game.id,
                    algorithm: 'ga',
                    architecture: winnerCfg,
                    weights,
                    bestScore: bestScore ?? 0,
                    generation: 1,
                  });
                }
                setStatusMsg('HPO-Sieger-Architektur & trainierte Gewichte übernommen und als Standard gespeichert!');
                setViewMode('parallel');
                setHudTick((t) => t + 1);
              }}
            />
          )}

          {viewMode === 'manual' && (
            <div className="flex flex-col items-center gap-3 rounded-2xl border border-slate-800/80 bg-[#080d1a] p-4">
              <div className="flex w-full flex-wrap items-center justify-between gap-2 text-xs">
                <span className="text-slate-300">
                  Steuerung: <strong className="font-mono text-cyan-300">{game.controlsHint}</strong>
                </span>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-emerald-300">
                    Score: {manualEnvRef.current?.getScore() ?? 0}
                  </span>
                  <span className="rounded bg-violet-500/15 px-2 py-0.5 font-mono text-[11px] text-violet-300">
                    Aufgenommen: {demoCount} Züge
                  </span>
                  <button
                    onClick={() => {
                      manualEnvRef.current?.reset(Math.floor(Math.random() * 10000), null);
                      setHudTick((t) => t + 1);
                    }}
                    className="rounded-lg bg-cyan-500/20 px-2.5 py-1 text-xs text-cyan-300 ring-1 ring-cyan-500/40 hover:bg-cyan-500/30"
                  >
                    Neustart
                  </button>
                  <button
                    onClick={handleTrainBehaviorCloning}
                    disabled={demoCount < 20}
                    title="Trainiert ein Netz per Supervised Learning (Cross-Entropy + Adam) auf deinen eigenen Spielzügen und startet damit die Evolution!"
                    className="rounded-lg bg-gradient-to-r from-violet-500 to-cyan-500 px-3 py-1 text-xs font-bold text-slate-950 shadow hover:from-violet-400 hover:to-cyan-400 disabled:opacity-40"
                  >
                    Imitation Learning (BC → GA)
                  </button>
                </div>
              </div>
              {bcResult && (
                <div className="w-full rounded-lg border border-emerald-500/30 bg-emerald-950/20 px-3 py-1.5 text-xs text-emerald-300">
                  {bcResult}
                </div>
              )}
              <canvas
                ref={manualCanvasRef}
                width={gameId === 'pinball' ? 260 : 420}
                height={gameId === 'pinball' ? 500 : 360}
                className={
                  gameId === 'pinball'
                    ? 'max-h-[500px] w-auto rounded-xl border border-slate-800 bg-[#050811]'
                    : 'max-h-[380px] w-full max-w-[420px] rounded-xl border border-slate-800 bg-[#050811]'
                }
              />
              {/* Touch D-Pad Controls for Mobile / Tablet Manual Play */}
              <div className="grid grid-cols-3 gap-2 pt-1 md:hidden">
                <div />
                <button
                  onTouchStart={(e) => {
                    e.preventDefault();
                    pressedKeysRef.current.add('ArrowUp');
                    lastKeyRef.current = 'ArrowUp';
                  }}
                  onTouchEnd={() => pressedKeysRef.current.delete('ArrowUp')}
                  onClick={() => { lastKeyRef.current = 'ArrowUp'; }}
                  className="flex h-12 w-14 items-center justify-center rounded-xl border border-slate-700 bg-slate-900 text-lg text-cyan-300 active:bg-cyan-500/25"
                >
                  ▲
                </button>
                <div />
                <button
                  onTouchStart={(e) => {
                    e.preventDefault();
                    pressedKeysRef.current.add('ArrowLeft');
                    lastKeyRef.current = 'ArrowLeft';
                  }}
                  onTouchEnd={() => pressedKeysRef.current.delete('ArrowLeft')}
                  onClick={() => { lastKeyRef.current = 'ArrowLeft'; }}
                  className="flex h-12 w-14 items-center justify-center rounded-xl border border-slate-700 bg-slate-900 text-lg text-cyan-300 active:bg-cyan-500/25"
                >
                  ◀
                </button>
                <button
                  onTouchStart={(e) => {
                    e.preventDefault();
                    pressedKeysRef.current.add(' ');
                    lastKeyRef.current = ' ';
                  }}
                  onTouchEnd={() => pressedKeysRef.current.delete(' ')}
                  onClick={() => { lastKeyRef.current = ' '; }}
                  className="flex h-12 w-14 items-center justify-center rounded-xl border border-emerald-500/40 bg-emerald-500/15 font-mono text-[11px] font-bold text-emerald-300 active:bg-emerald-500/30"
                >
                  ACT
                </button>
                <button
                  onTouchStart={(e) => {
                    e.preventDefault();
                    pressedKeysRef.current.add('ArrowRight');
                    lastKeyRef.current = 'ArrowRight';
                  }}
                  onTouchEnd={() => pressedKeysRef.current.delete('ArrowRight')}
                  onClick={() => { lastKeyRef.current = 'ArrowRight'; }}
                  className="flex h-12 w-14 items-center justify-center rounded-xl border border-slate-700 bg-slate-900 text-lg text-cyan-300 active:bg-cyan-500/25"
                >
                  ▶
                </button>
                <div />
                <button
                  onTouchStart={(e) => {
                    e.preventDefault();
                    pressedKeysRef.current.add('ArrowDown');
                    lastKeyRef.current = 'ArrowDown';
                  }}
                  onTouchEnd={() => pressedKeysRef.current.delete('ArrowDown')}
                  onClick={() => { lastKeyRef.current = 'ArrowDown'; }}
                  className="flex h-12 w-14 items-center justify-center rounded-xl border border-slate-700 bg-slate-900 text-lg text-cyan-300 active:bg-cyan-500/25"
                >
                  ▼
                </button>
                <div />
              </div>
            </div>
          )}

          {/* Metrics Chart (with Run History & DQN Loss/Epsilon) */}
          <MetricsChart
            metrics={engine?.metrics ?? []}
            algorithm={activeAlg}
            previousRuns={runHistory}
            onClearHistory={() => setRunHistory([])}
          />

          {/* Active Mission Banner (only shown in Sandbox when a Campaign Mission is running!) */}
          {activeMissionId && (
            <MissionCenter
              activeMissionId={activeMissionId}
              solvedIds={solvedMissions}
              onStartMission={handleStartMission}
              onExitMission={() => setActiveMissionId(null)}
            />
          )}

          {/* Interactive Guided Mission Coach */}
          <div className="rounded-2xl border border-slate-800/80 bg-[#080d1a] p-3">
            <div className="flex items-center justify-between">
              <button
                onClick={() => setShowCoach((s) => !s)}
                className="flex items-center gap-2 text-left text-xs font-semibold uppercase tracking-wider text-emerald-400"
              >
                <BookOpen className="h-4 w-4" />
                Interaktiver Lernpfad — Von 0 zur eigenen {game.name}-KI
              </button>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => {
                    setGuideTab('ga-vs-dqn');
                    setGuideOpen(true);
                  }}
                  className="rounded-lg bg-slate-900 px-2 py-0.5 text-[11px] text-cyan-300 hover:bg-slate-800"
                >
                  GA vs. DQN erklärt →
                </button>
                <button
                  onClick={() => setShowCoach((s) => !s)}
                  className="text-xs text-slate-500 hover:text-slate-300"
                >
                  {showCoach ? 'Ausblenden' : 'Anzeigen'}
                </button>
              </div>
            </div>
            {showCoach && (
              <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
                {[
                  {
                    done: (engine?.generation ?? 1) >= 5 || (engine?.episode ?? 1) >= 10,
                    title: '1. Evolution starten',
                    desc: 'Lass min. 5 Generationen laufen (oder nutze Multi-Core 8T) und beobachte die Lernkurve.',
                    actionLabel: multiCore ? 'Läuft (8T)' : 'Multi-Core an',
                    onAction: () => {
                      if (activeAlg === 'ga') {
                        setMultiCore(true);
                        setRunning(true);
                      }
                    },
                  },
                  {
                    done: rightMode === 'sensors',
                    title: '2. Sensoren verstehen',
                    desc: 'Schau dir an, WAS die KI sieht & klebe testweise einen Sensor ab!',
                    actionLabel: 'Sensoren öffnen',
                    onAction: () => setRightMode('sensors'),
                  },
                  {
                    done: editedCodeOnce,
                    title: '3. Reward tunen',
                    desc: 'Ändere einen Wert in reward.js und klicke „Code live anwenden“.',
                    actionLabel: 'reward.js öffnen',
                    onAction: () => {
                      setRightMode('code');
                      setCodeTab('reward.js');
                    },
                  },
                  {
                    done: usedReplayOnce,
                    title: '4. Replay-Race',
                    desc: 'Vergleiche Gen 1 gegen deine beste Generation parallel nebeneinander!',
                    actionLabel: 'Zum Replay-Race',
                    onAction: () => {
                      setViewMode('replay');
                      setUsedReplayOnce(true);
                    },
                  },
                  {
                    done: usedDqnOnce,
                    title: '5. Deep RL (DQN)',
                    desc: 'Schalte von Evolution (GA) auf Backpropagation (DQN) um und vergleiche.',
                    actionLabel: 'DQN testen',
                    onAction: () => switchAlgorithm('dqn'),
                  },
                ].map((m, i) => (
                  <div
                    key={i}
                    className={`flex flex-col justify-between rounded-xl border p-2.5 text-xs transition ${
                      m.done
                        ? 'border-emerald-500/35 bg-emerald-950/15'
                        : 'border-slate-800 bg-slate-950/60'
                    }`}
                  >
                    <div>
                      <div className="mb-1 flex items-center gap-1.5 font-semibold text-slate-200">
                        {m.done ? (
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                        ) : (
                          <Circle className="h-3.5 w-3.5 shrink-0 text-slate-600" />
                        )}
                        {m.title}
                      </div>
                      <p className="text-[11px] leading-snug text-slate-400">{m.desc}</p>
                    </div>
                    <button
                      onClick={m.onAction}
                      className="mt-2 w-full rounded bg-cyan-500/15 px-2 py-1 font-mono text-[10px] text-cyan-300 hover:bg-cyan-500/25"
                    >
                      {m.actionLabel} →
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* RIGHT COLUMN (5/12): Visual Builder + Live Neural Graph OR 3-File Monaco Editor */}
        <section className="flex flex-col gap-3 xl:col-span-5">
          {/* Right Workbench Mode Switcher (3 Tabs: Builder, Sensoren & Events, 3-File Code) */}
          <div className="flex items-center justify-between rounded-2xl border border-slate-800/80 bg-[#080d1a] p-1.5">
            <div className="grid w-full grid-cols-3 gap-1.5">
              <button
                onClick={() => setRightMode('builder')}
                className={`flex items-center justify-center gap-1.5 rounded-xl py-2 text-xs font-semibold transition ${
                  rightMode === 'builder'
                    ? 'bg-gradient-to-r from-cyan-500/20 to-violet-500/20 text-white ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                }`}
              >
                <Sliders className="h-3.5 w-3.5 text-cyan-400" />
                {t.tabBuilder}
              </button>
              <button
                onClick={() => setRightMode('sensors')}
                className={`flex items-center justify-center gap-1.5 rounded-xl py-2 text-xs font-semibold transition ${
                  rightMode === 'sensors'
                    ? 'bg-gradient-to-r from-cyan-500/20 to-violet-500/20 text-white ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                }`}
              >
                <Eye className="h-3.5 w-3.5 text-amber-400" />
                {t.tabSensors}
              </button>
              <button
                onClick={() => setRightMode('code')}
                className={`flex items-center justify-center gap-1.5 rounded-xl py-2 text-xs font-semibold transition ${
                  rightMode === 'code'
                    ? 'bg-gradient-to-r from-cyan-500/20 to-violet-500/20 text-white ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                }`}
              >
                <Code2 className="h-3.5 w-3.5 text-emerald-400" />
                {t.tabCode}
                {dirty && <span className="h-2 w-2 rounded-full bg-amber-400" />}
              </button>
            </div>
          </div>

          {rightMode === 'builder' && (
            <div className="space-y-3">
              <NeuralGraph
                snapshot={netSnapshot}
                inputLabels={game.inputLabels}
                actionLabels={game.actionLabels}
                compact
              />
              <VisualArchBuilder
                config={parsedArch}
                inputCount={game.inputLabels.length}
                outputCount={game.actionLabels.length}
                paramCount={engine?.getParamCount() ?? 0}
                autoTuneStatus={engine?.autoTuneStatus}
                effectiveMutRate={engine?.effectiveMutationRate}
                effectiveMutStr={engine?.effectiveMutationStrength}
                beginnerMode={isBeginner}
                lang={lang}
                onChangeConfig={handleVisualConfigChange}
                onLiveGrow={() => {
                  const next = engineRef.current?.growTopology(2);
                  if (next) {
                    setFiles((prev) => ({
                      ...prev,
                      architectureJson: JSON.stringify(next, null, 2),
                    }));
                    setStatusMsg(
                      `Net2Wider Live-Wachstum: Hidden 1 → ${next.hiddenLayers[0]?.units} Neuronen (Gewichte erhalten!)`
                    );
                    setHudTick((t) => t + 1);
                  }
                }}
                onLivePrune={() => {
                  const next = engineRef.current?.pruneTopology(2);
                  if (next) {
                    setFiles((prev) => ({
                      ...prev,
                      architectureJson: JSON.stringify(next, null, 2),
                    }));
                    setStatusMsg(
                      `Magnitude Pruning: Hidden 1 → ${next.hiddenLayers[0]?.units} Neuronen (schwächste entfernt!)`
                    );
                    setHudTick((t) => t + 1);
                  }
                }}
              />
            </div>
          )}

          {rightMode === 'sensors' && (
            <SensorInspector
              gameId={gameId}
              inputLabels={game.inputLabels}
              liveObs={leadSlot?.lastObs ?? []}
              sensorMask={engine?.sensorMask ?? game.inputLabels.map(() => true)}
              liveState={leadSlot?.prevState ?? {}}
              onToggleSensor={(idx) => {
                if (!engineRef.current) return;
                engineRef.current.sensorMask = engineRef.current.sensorMask.map((v, i) =>
                  i === idx ? !v : v
                );
                setHudTick((t) => t + 1);
              }}
              onEnableAllSensors={() => {
                if (!engineRef.current) return;
                engineRef.current.sensorMask = game.inputLabels.map(() => true);
                setHudTick((t) => t + 1);
              }}
              onOpenRewardFile={() => {
                setRightMode('code');
                setCodeTab('reward.js');
              }}
            />
          )}

          {rightMode === 'code' && (
            <div className="flex-1">
              <CodeWorkbench
                files={files}
                gameName={game.name}
                inputLabels={game.inputLabels}
                lang={lang}
                activeTab={codeTab}
                onSelectTab={setCodeTab}
                onChangeFiles={(next) => {
                  setFiles(next);
                  setDirty(true);
                }}
                onApplyCode={() => {
                  setEditedCodeOnce(true);
                  applyCodeFiles(files);
                }}
                onResetDefault={() => {
                  const basePreset = activeAlg === 'ga' ? game.defaultBlueprint : game.dqnBlueprint;
                  const preset = localizeBlueprintFiles(
                    basePreset,
                    game.defaultBlueprint.rewardCode,
                    gameId,
                    game.name,
                    game.inputLabels,
                    lang
                  );
                  setFiles(preset);
                  setDirty(false);
                  applyCodeFiles(preset);
                }}
                error={codeError}
                statusMsg={statusMsg}
                dirty={dirty}
                beginnerMode={isBeginner}
              />
            </div>
          )}
        </section>
      </main>
          )}
        </div>
      </div>

      {/* Mobile Bottom Navigation Bar (one-thumb friendly on smartphones!) */}
      <nav className="fixed inset-x-0 bottom-0 z-30 flex items-center justify-around border-t border-slate-800/90 bg-[#060913]/95 px-2 py-1.5 backdrop-blur-md md:hidden">
        <button
          onClick={() => {
            poolRef.current?.stop();
            setMultiCore(false);
            setRunning(false);
            setWorkspaceMode('campaign');
          }}
          className={`flex flex-col items-center gap-0.5 rounded-lg px-3 py-1 text-[10.5px] font-semibold ${
            workspaceMode === 'campaign' ? 'text-amber-300' : 'text-slate-400'
          }`}
        >
          <Compass className="h-4 w-4" />
          <span>{t.navCampaign}</span>
        </button>
        <button
          onClick={() => setWorkspaceMode('games')}
          className={`flex flex-col items-center gap-0.5 rounded-lg px-3 py-1 text-[10.5px] font-semibold ${
            workspaceMode === 'games' ? 'text-cyan-300' : 'text-slate-400'
          }`}
        >
          <Gamepad2 className="h-4 w-4" />
          <span>Sandbox</span>
        </button>
        <button
          onClick={() => {
            poolRef.current?.stop();
            setMultiCore(false);
            setRunning(false);
            setWorkspaceMode('datalab');
          }}
          className={`flex flex-col items-center gap-0.5 rounded-lg px-3 py-1 text-[10.5px] font-semibold ${
            workspaceMode === 'datalab' ? 'text-emerald-300' : 'text-slate-400'
          }`}
        >
          <Database className="h-4 w-4" />
          <span>Data-Lab</span>
        </button>
        <button
          onClick={() => {
            setGuideTab('basics');
            setGuideOpen(true);
          }}
          className="flex flex-col items-center gap-0.5 rounded-lg px-3 py-1 text-[10.5px] font-semibold text-slate-400"
        >
          <GraduationCap className="h-4 w-4 text-violet-400" />
          <span>Guide</span>
        </button>
      </nav>

      <AIGuideModal
        open={guideOpen}
        onClose={() => setGuideOpen(false)}
        initialTab={guideTab}
        lang={lang}
        neuronStageDone={completedStages.includes('stage-neuron')}
        onCompleteNeuronStage={() => markStageDone('stage-neuron')}
      />
      {/* Keep hudTick referenced so linter knows it's intentional */}
      <span className="hidden">{hudTick}</span>
    </div>
  );
}
