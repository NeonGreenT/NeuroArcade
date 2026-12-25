import { NeuralNetwork } from './neuralNet';
import {
  AgentContext,
  compileAgentCode,
  compileRewardCode,
  compileSensorsCode,
  parseArchitecture,
  PolicyFn,
  RewardFn,
  SensorsFn,
} from './sandbox';
import {
  ActivationType,
  AIBlueprintFiles,
  ArchitectureConfig,
  GameEnvironment,
  GameMeta,
  GameStepResult,
  NetworkSnapshot,
  RecordedReplay,
  SerializedModel,
  TrainingMetricPoint,
} from './types';

interface AgentSlot {
  env: GameEnvironment;
  net: NeuralNetwork;
  fitness: number;
  score: number;
  steps: number;
  done: boolean;
  seed: number;
  prevState: Record<string, number | boolean>;
  actions: number[];
  lastObs: number[];
  lastOutputs: number[];
}

interface ReplayTransition {
  state: number[];
  action: number;
  reward: number;
  nextState: number[];
  done: boolean;
}

const MAX_REPLAY_ACTIONS = 8000;

export class TrainingEngine {
  readonly game: GameMeta;
  config: ArchitectureConfig;
  rewardFn: RewardFn;
  policyFn: PolicyFn;
  sensorsFn: SensorsFn | null = null;
  /** Optional hook fired when Auto-Topology mutates hiddenLayers live */
  onTopologyChanged?: (nextConfig: ArchitectureConfig) => void;

  slots: AgentSlot[] = [];
  generation = 1;
  episode = 1;
  totalSteps = 0;
  bestFitnessEver = -Infinity;
  bestScoreEver = 0;
  lastGenBestScore = 0;
  lastGenAvgScore = 0;
  bestNet: NeuralNetwork | null = null;
  lastGenBestNet: NeuralNetwork | null = null;
  /** Capability-driven Self-Play (Hall-of-Fame opponent clone) */
  selfPlay = false;
  opponentNet: NeuralNetwork | null = null;
  /** Capability-driven Afterstate Value-Network mode (e.g. Tetris placements) */
  afterstateMode = false;

  // DQN state
  qNet: NeuralNetwork | null = null;
  targetNet: NeuralNetwork | null = null;
  replayBuffer: ReplayTransition[] = [];
  replayCursor = 0;
  epsilon = 1.0;
  lastLoss = 0;
  dqnSteps = 0;

  metrics: TrainingMetricPoint[] = [];
  replays: RecordedReplay[] = [];
  runtimeError: string | null = null;
  maxStepsPerRun: number | null = null;
  /** Optional boolean mask per input sensor (false = masked to 0 for experiments!) */
  sensorMask: boolean[] = [];
  /** Auto-Tune stagnation tracking for GA */
  stagnationGens = 0;
  effectiveMutationRate = 0.14;
  effectiveMutationStrength = 0.35;
  autoTuneStatus = 'Standard';
  /** Auto-checkpoint before Hot-Reload for instant Undo */
  private lastRewardSrc = '';
  private backupBestNet: NeuralNetwork | null = null;

  private seedCounter = 1001;

  constructor(game: GameMeta, files: AIBlueprintFiles) {
    this.game = game;
    const archRes = parseArchitecture(files.architectureJson);
    const rewRes = compileRewardCode(files.rewardCode);
    const agRes = compileAgentCode(files.agentCode);
    const sensRes = compileSensorsCode(files.sensorsCode);

    if (!archRes.config || !rewRes.fn || !agRes.fn || sensRes.error) {
      throw new Error(
        archRes.error || rewRes.error || agRes.error || sensRes.error || 'Ungültiger Blueprint'
      );
    }

    this.config = archRes.config;
    this.rewardFn = rewRes.fn;
    this.policyFn = agRes.fn;
    this.sensorsFn = sensRes.fn;
    this.lastRewardSrc = files.rewardCode;
    this.rebuildAll();
  }

  private buildLayerSpec(): { sizes: number[]; activations: ActivationType[] } {
    const inSize = this.game.inputLabels.length;
    const outSize = this.game.actionLabels.length;
    const sizes = [inSize, ...this.config.hiddenLayers.map((l) => l.units), outSize];
    const activations: ActivationType[] = [
      ...this.config.hiddenLayers.map((l) => l.activation),
      this.config.outputActivation,
    ];
    return { sizes, activations };
  }

  rebuildAll(): void {
    const { sizes, activations } = this.buildLayerSpec();
    this.generation = 1;
    this.episode = 1;
    this.totalSteps = 0;
    this.bestFitnessEver = -Infinity;
    this.bestScoreEver = 0;
    this.lastGenBestScore = 0;
    this.lastGenAvgScore = 0;
    this.metrics = [];
    this.replays = [];
    this.runtimeError = null;
    this.stagnationGens = 0;
    this.effectiveMutationRate = this.config.ga.mutationRate;
    this.effectiveMutationStrength = this.config.ga.mutationStrength;
    this.autoTuneStatus = this.config.ga.autoTune ? 'Aktiv (Start)' : 'Aus';
    if (this.sensorMask.length !== this.game.inputLabels.length) {
      this.sensorMask = this.game.inputLabels.map(() => true);
    }

    if (this.config.algorithm === 'ga') {
      this.qNet = null;
      this.targetNet = null;
      this.replayBuffer = [];
      const pop = Math.max(4, Math.min(250, this.config.ga.populationSize));
      const baseSeed = this.seedCounter++;
      this.slots = Array.from({ length: pop }, (_, idx) => {
        const env = this.game.createEnv();
        const seed = baseSeed + (idx % 4); // small seed variety so agents generalize
        const init = env.reset(seed, this.maxStepsPerRun);
        const net = new NeuralNetwork(sizes, activations);
        const out = net.forward(init.observation);
        return {
          env,
          net,
          fitness: 0,
          score: 0,
          steps: 0,
          done: false,
          seed,
          prevState: env.getStateSummary(),
          actions: [],
          lastObs: init.observation,
          lastOutputs: out,
        };
      });
      this.bestNet = this.slots[0].net.clone();
    } else {
      // DQN mode: 1 main network + 4 parallel rollout environments for rich visualization & faster data!
      this.qNet = new NeuralNetwork(sizes, activations);
      this.targetNet = this.qNet.clone();
      this.bestNet = this.qNet.clone();
      this.replayBuffer = [];
      this.replayCursor = 0;
      this.epsilon = this.config.dqn.epsilonStart;
      this.lastLoss = 0;
      this.dqnSteps = 0;

      const parallelRollouts = 4;
      this.slots = Array.from({ length: parallelRollouts }, () => {
        const env = this.game.createEnv();
        const seed = this.seedCounter++;
        const init = env.reset(seed, this.maxStepsPerRun);
        const out = this.qNet!.forward(init.observation);
        return {
          env,
          net: this.qNet!,
          fitness: 0,
          score: 0,
          steps: 0,
          done: false,
          seed,
          prevState: env.getStateSummary(),
          actions: [],
          lastObs: init.observation,
          lastOutputs: out,
        };
      });
    }
  }

  /**
   * Hot-reloads user code. Preserves trained weights unless architecture/algorithm changed!
   * Also saves an undo checkpoint & flushes DQN Replay Buffer if reward.js changed.
   */
  applyBlueprint(files: AIBlueprintFiles): {
    error: string | null;
    rebuilt: boolean;
    flushedBuffer: boolean;
  } {
    const archRes = parseArchitecture(files.architectureJson);
    if (archRes.error || !archRes.config)
      return { error: archRes.error, rebuilt: false, flushedBuffer: false };
    const rewRes = compileRewardCode(files.rewardCode);
    if (rewRes.error || !rewRes.fn)
      return { error: rewRes.error, rebuilt: false, flushedBuffer: false };
    const agRes = compileAgentCode(files.agentCode);
    if (agRes.error || !agRes.fn)
      return { error: agRes.error, rebuilt: false, flushedBuffer: false };
    const sensRes = compileSensorsCode(files.sensorsCode);
    if (sensRes.error)
      return { error: sensRes.error, rebuilt: false, flushedBuffer: false };

    // Save undo checkpoint of best weights before applying changes
    const curBest = this.bestNet ?? this.slots[0]?.net;
    if (curBest) this.backupBestNet = curBest.clone();

    const oldLayers = JSON.stringify(this.config.hiddenLayers) + this.config.outputActivation;
    const newLayers =
      JSON.stringify(archRes.config.hiddenLayers) + archRes.config.outputActivation;
    const needsRebuild =
      oldLayers !== newLayers || this.config.algorithm !== archRes.config.algorithm;

    const rewardChanged = files.rewardCode !== this.lastRewardSrc;
    this.lastRewardSrc = files.rewardCode;
    this.config = archRes.config;
    this.rewardFn = rewRes.fn;
    this.policyFn = agRes.fn;
    this.sensorsFn = sensRes.fn;
    this.runtimeError = null;

    // When reward.js changes, old bestFitnessEver is on a different scale -> reset fitness threshold
    // so bestNet immediately tracks the real best living agent under the new reward!
    if (rewardChanged) {
      this.bestFitnessEver = -Infinity;
      this.bestNet = this.lastGenBestNet ? this.lastGenBestNet.clone() : null;
      this.stagnationGens = 0;
    }

    if (needsRebuild) {
      this.rebuildAll();
      return { error: null, rebuilt: true, flushedBuffer: false };
    }

    // Live Population Hot-Resize (NO weight loss, NO generation/score reset!)
    if (
      this.config.algorithm === 'ga' &&
      this.slots.length > 0 &&
      this.slots.length !== this.config.ga.populationSize
    ) {
      this.resizePopulationLive(this.config.ga.populationSize);
    }

    // Prevent stale-reward poisoning in DQN Replay Buffer when reward.js was edited!
    let flushedBuffer = false;
    if (this.config.algorithm === 'dqn' && rewardChanged && this.replayBuffer.length > 0) {
      this.replayBuffer = [];
      this.replayCursor = 0;
      flushedBuffer = true;
    }

    return { error: null, rebuilt: false, flushedBuffer };
  }

  /** Toggles Hall-of-Fame Self-Play for games with supportsSelfPlay capability */
  setSelfPlay(enabled: boolean): void {
    this.selfPlay = enabled && Boolean(this.game.supportsSelfPlay);
    if (this.selfPlay) {
      const src = this.lastGenBestNet ?? this.bestNet ?? this.slots[0]?.net;
      this.opponentNet = src ? src.clone() : null;
    } else {
      this.opponentNet = null;
    }
    for (const s of this.slots) {
      s.env.setOpponentNet?.(this.opponentNet);
    }
  }

  /** Toggles Afterstate Value-Network evaluation for games with supportsAfterstate */
  setAfterstateMode(enabled: boolean): void {
    this.afterstateMode = enabled && Boolean(this.game.supportsAfterstate);
  }

  /** Periodically ratchets the Hall-of-Fame Self-Play opponent up to the latest champion */
  refreshSelfPlayOpponent(champ: NeuralNetwork, force = false): void {
    if (!this.selfPlay) return;
    if (force || !this.opponentNet || this.generation % 5 === 0) {
      this.opponentNet = champ.clone();
      for (const s of this.slots) {
        s.env.setOpponentNet?.(this.opponentNet);
      }
    }
  }

  /** Resizes the GA population live WITHOUT losing any trained weights, generation, or metrics! */
  private resizePopulationLive(targetPop: number): void {
    const nextPop = Math.max(4, Math.min(250, Math.floor(targetPop)));
    if (this.slots.length === nextPop || this.slots.length === 0) return;

    const sorted = [...this.slots].sort((a, b) => b.fitness - a.fitness);
    if (nextPop < sorted.length) {
      this.slots = sorted.slice(0, nextPop);
      return;
    }

    const elitePoolSize = Math.max(1, Math.min(sorted.length, this.config.ga.eliteCount));
    const mutRate = Math.min(0.2, Math.max(0.02, this.config.ga.mutationRate));
    const mutStr = Math.min(0.3, Math.max(0.03, this.config.ga.mutationStrength));
    const baseSeed = this.seedCounter++;

    while (this.slots.length < nextPop) {
      const parent = sorted[this.slots.length % elitePoolSize].net;
      const child = parent.clone();
      child.mutate(mutRate, mutStr);
      const env = this.game.createEnv();
      const seed = baseSeed + (this.slots.length % 4);
      const init = env.reset(seed, this.maxStepsPerRun);
      const out = child.forward(init.observation);
      this.slots.push({
        env,
        net: child,
        fitness: 0,
        score: 0,
        steps: 0,
        done: false,
        seed,
        prevState: env.getStateSummary(),
        lastObs: init.observation,
        lastOutputs: out,
        actions: [],
      });
    }
  }

  /** Applies sensorMask AND optional custom sensors.js transform safely */
  transformObservation(obs: number[], state: Record<string, number | boolean>): number[] {
    let out = this.applyMask(obs);
    if (this.sensorsFn) {
      try {
        const res = this.sensorsFn(out, state);
        if (Array.isArray(res) && res.length === obs.length) out = res;
      } catch (e) {
        this.runtimeError = `Laufzeitfehler in sensors.js: ${(e as Error).message}`;
      }
    }
    return out;
  }

  /** Function-preserving live topology growth (NEAT / Net2Wider): keeps 100% of learned weights! */
  growTopology(addUnits = 2): ArchitectureConfig | null {
    if (this.config.hiddenLayers.length === 0) return null;
    const actualUnits = this.slots[0]?.net.layerSizes[1] ?? this.config.hiddenLayers[0].units;
    if (actualUnits >= 48) return null;
    const actualAdd = Math.min(addUnits, 48 - actualUnits);
    if (actualAdd <= 0) return null;

    if (this.bestNet) this.bestNet = this.bestNet.growHiddenLayer(0, actualAdd);
    for (let i = 0; i < this.slots.length; i++) {
      this.slots[i].net = this.slots[i].net.growHiddenLayer(0, actualAdd);
    }
    if (this.qNet && this.targetNet) {
      this.qNet = this.qNet.growHiddenLayer(0, actualAdd);
      this.targetNet = this.targetNet.growHiddenLayer(0, actualAdd);
    }
    const nextUnits = actualUnits + actualAdd;
    this.config = {
      ...this.config,
      hiddenLayers: this.config.hiddenLayers.map((l, idx) =>
        idx === 0 ? { ...l, units: nextUnits } : l
      ),
    };
    this.stagnationGens = 0;
    this.autoTuneStatus = `Auto-Topology: +${actualAdd} Neuronen → ${nextUnits}`;
    this.onTopologyChanged?.(this.config);
    return this.config;
  }

  /** Live magnitude pruning: removes weakest hidden neurons without resetting training! */
  pruneTopology(removeUnits = 2): ArchitectureConfig | null {
    if (this.config.hiddenLayers.length === 0) return null;
    const actualUnits = this.slots[0]?.net.layerSizes[1] ?? this.config.hiddenLayers[0].units;
    if (actualUnits <= 4) return null;
    const actualRem = Math.min(removeUnits, actualUnits - 4);
    if (actualRem <= 0) return null;

    if (this.bestNet) {
      this.backupBestNet = this.bestNet.clone();
      this.bestNet = this.bestNet.pruneHiddenLayer(0, actualRem);
      // Reset fitness threshold so bestNet immediately updates if another agent outperforms it
      this.bestFitnessEver = -Infinity;
    }
    for (let i = 0; i < this.slots.length; i++) {
      this.slots[i].net = this.slots[i].net.pruneHiddenLayer(0, actualRem);
    }
    if (this.qNet && this.targetNet) {
      this.qNet = this.qNet.pruneHiddenLayer(0, actualRem);
      this.targetNet = this.targetNet.pruneHiddenLayer(0, actualRem);
    }
    const nextUnits = actualUnits - actualRem;
    this.config = {
      ...this.config,
      hiddenLayers: this.config.hiddenLayers.map((l, idx) =>
        idx === 0 ? { ...l, units: nextUnits } : l
      ),
    };
    this.autoTuneStatus = `Pruning: −${actualRem} Neuronen → ${nextUnits}`;
    this.onTopologyChanged?.(this.config);
    return this.config;
  }

  /**
   * Self-damping Auto-Tune (shared by single-core & multi-core GA):
   * - Never stays stuck in permanent Kick mode!
   * - Automatically damps mutation (0 immigrants) when near ceiling OR when avgScore drops!
   * - Fires only short 3-gen exploration pulses on genuine plateaus, then cools down to consolidate.
   */
  computeAdaptiveMutation(genBestScore: number, genAvgScore: number): {
    mutRate: number;
    mutStr: number;
    injectFresh: number;
  } {
    const baseRate = this.config.ga.mutationRate;
    const baseStr = this.config.ga.mutationStrength;
    if (!this.config.ga.autoTune) {
      this.autoTuneStatus = 'Aus';
      this.effectiveMutationRate = baseRate;
      this.effectiveMutationStrength = baseStr;
      return { mutRate: baseRate, mutStr: baseStr, injectFresh: 0 };
    }

    // Rolling average of previous 3 generations for regression detection
    const recent = this.metrics.slice(-3);
    const prevAvg =
      recent.length >= 2
        ? recent.reduce((acc, m) => acc + (m.avgScore ?? 0), 0) / recent.length
        : genAvgScore;

    let mutRate = baseRate;
    let mutStr = baseStr;
    let injectFresh = 0;

    // 1. Near-ceiling / high-performance convergence -> self-damp automatically!
    if (this.bestScoreEver >= 10 && genBestScore >= this.bestScoreEver * 0.96 && this.stagnationGens >= 4) {
      mutRate = Math.max(0.015, baseRate * 0.45);
      mutStr = Math.max(0.03, baseStr * 0.45);
      injectFresh = 0;
      this.autoTuneStatus = 'Konvergenz → Selbst-Drosselung ✓';
    }
    // 2. Regression guard: if avgScore dropped sharply (>20%), immediately damp instead of kicking!
    else if (prevAvg >= 15 && genAvgScore < prevAvg * 0.8) {
      mutRate = Math.max(0.02, baseRate * 0.5);
      mutStr = Math.max(0.04, baseStr * 0.5);
      injectFresh = 0;
      this.autoTuneStatus = 'Ø-Einbruch erkannt → Drosselung ✓';
    }
    // 3. Genuine plateau -> short 3-gen pulse every 12 gens, then cool down for 9 gens!
    else if (this.stagnationGens >= 10) {
      const cyclePos = (this.stagnationGens - 10) % 12;
      if (cyclePos < 3) {
        mutRate = Math.min(0.45, baseRate * 1.65);
        mutStr = Math.min(0.85, baseStr * 1.5);
        injectFresh = Math.max(1, Math.floor(this.slots.length * 0.08));
        this.autoTuneStatus = `Plateau-Impuls (${cyclePos + 1}/3) → Suche`;
      } else {
        mutRate = Math.max(0.02, baseRate * 0.65);
        mutStr = Math.max(0.04, baseStr * 0.65);
        injectFresh = 0;
        this.autoTuneStatus = `Abkühl-Phase (${cyclePos - 2}/9) → Stabilisieren`;
      }
    }
    // 4. Active progress -> gentle fine-tuning
    else if (this.stagnationGens <= 2 && this.generation > 8) {
      mutRate = Math.max(0.025, baseRate * 0.7);
      mutStr = Math.max(0.05, baseStr * 0.65);
      this.autoTuneStatus = 'Fortschritt → Feinschliff';
    } else {
      this.autoTuneStatus = `Aktiv (${this.stagnationGens}G seit Rekord)`;
    }

    this.effectiveMutationRate = mutRate;
    this.effectiveMutationStrength = mutStr;
    return { mutRate, mutStr, injectFresh };
  }

  /**
   * Evaluates a candidate network on 3 fixed seeds for fast safe-pruning comparison.
   */
  private quickEvalFitness(net: NeuralNetwork, baseSeed: number, numSeeds = 3): number {
    const numActions = this.game.actionLabels.length;
    let totalFit = 0;
    for (let k = 0; k < numSeeds; k++) {
      const env = this.game.createEnv();
      const init = env.reset(baseSeed + k * 131, 4000);
      let obs = init.observation;
      let prevState = env.getStateSummary();
      let done = init.done;
      let steps = 0;
      while (!done && steps < 4000) {
        const inp = this.transformObservation(obs, prevState);
        const out = net.forwardRaw(inp);
        let action = 0;
        for (let i = 1; i < numActions; i++) if (out[i] > out[action]) action = i;
        const res = env.step(action);
        const nextState = env.getStateSummary();
        try {
          const r = this.rewardFn(prevState, nextState, action, res.events);
          if (Number.isFinite(r)) totalFit += Math.max(-1000, Math.min(1000, r));
        } catch {
          break;
        }
        prevState = nextState;
        obs = res.observation;
        done = res.done;
        steps++;
      }
    }
    return totalFit / numSeeds;
  }

  /**
   * Bidirectional Auto-Topology step:
   * 1. If network has > 10 hidden units, tests pruning -2 neurons on 3 seeds against the current champion.
   *    Commits pruning ONLY if >= 96% fitness is preserved (zero risk of breaking a trained brain!).
   * 2. Otherwise, if < 32 units, grows +2 neurons via function-preserving Net2Wider!
   */
  autoTopologyStep(): void {
    if (this.config.hiddenLayers.length === 0) return;
    const actualUnits = this.slots[0]?.net.layerSizes[1] ?? this.config.hiddenLayers[0].units;
    const champ = this.bestNet ?? this.slots[0]?.net;
    if (!champ) return;

    // Try safe compression first when network is above compact size (> 10 neurons)
    if (actualUnits > 10) {
      const testSeed = 77000 + this.generation * 17;
      const baseFit = this.quickEvalFitness(champ, testSeed, 3);
      const prunedCand = champ.pruneHiddenLayer(0, 2);
      const prunedFit = this.quickEvalFitness(prunedCand, testSeed, 3);
      if (prunedFit >= baseFit * 0.96 && baseFit > 0) {
        this.pruneTopology(2);
        this.stagnationGens = 0;
        this.autoTuneStatus = `Auto-Topology: −2 komprimiert → ${actualUnits - 2}N ✓`;
        return;
      }
    }

    // All existing neurons are load-bearing -> grow +2 if still below cap
    if (actualUnits < 32) {
      this.growTopology(2);
    } else {
      this.stagnationGens = 0;
      this.autoTuneStatus = `Auto-Topology: Optimum bei ${actualUnits}N gehalten`;
    }
  }

  /** Restores the last auto-checkpointed weights (if architecture still matches) */
  restoreBackupWeights(): boolean {
    if (!this.backupBestNet) return false;
    const targetNet = this.slots[0]?.net;
    if (!targetNet) return false;
    if (JSON.stringify(targetNet.layerSizes) !== JSON.stringify(this.backupBestNet.layerSizes)) {
      return false;
    }
    this.bestNet = this.backupBestNet.clone();
    if (this.config.algorithm === 'ga') {
      for (let i = 0; i < this.slots.length; i++) {
        this.slots[i].net = this.backupBestNet.clone();
        if (i > 0) this.slots[i].net.mutate(0.05, 0.12);
      }
    } else if (this.qNet && this.targetNet) {
      this.qNet.copyFrom(this.backupBestNet);
      this.targetNet.copyFrom(this.backupBestNet);
    }
    this.runtimeError = null;
    return true;
  }

  /** Forces current GA generation to finish & evolve immediately (useful if 1 agent loops at ∞ limit) */
  forceFinishGeneration(): void {
    if (this.config.algorithm === 'ga') {
      this.evolveGeneration();
    }
  }

  /** Evaluates best network on 5 unseen validation seeds to detect overfitting vs. generalization */
  evaluateOnUnseenSeeds(numSeeds = 5): {
    avgScore: number;
    minScore: number;
    maxScore: number;
    scores: number[];
  } {
    const net = (this.bestNet ?? this.slots[this.getLeadSlotIndex()]?.net)?.clone();
    if (!net) return { avgScore: 0, minScore: 0, maxScore: 0, scores: [] };
    const scores: number[] = [];
    const numActions = this.game.actionLabels.length;
    const baseSeed = 900000 + Math.floor(Math.random() * 50000);

    const valStepLimit = this.maxStepsPerRun ?? 40000;
    for (let k = 0; k < numSeeds; k++) {
      const env = this.game.createEnv();
      if (this.selfPlay && this.opponentNet) env.setOpponentNet?.(this.opponentNet);
      const init = env.reset(baseSeed + k * 97, valStepLimit);
      let obs = init.observation;
      let done = init.done;
      let steps = 0;
      while (!done && steps < valStepLimit) {
        let res: GameStepResult;
        if (this.afterstateMode && env.getAfterstates && env.stepAfterstate) {
          const cands = env.getAfterstates();
          let bestIdx = 0;
          let bestVal = -Infinity;
          const st = env.getStateSummary();
          for (let c = 0; c < cands.length; c++) {
            const v = net.forwardRaw(this.transformObservation(cands[c], st))[0] ?? -Infinity;
            if (v > bestVal) {
              bestVal = v;
              bestIdx = c;
            }
          }
          res = env.stepAfterstate(bestIdx);
        } else {
          const masked = this.transformObservation(obs, env.getStateSummary());
          const ctx: AgentContext = {
            algorithm: this.config.algorithm,
            epsilon: 0,
            numActions,
            step: steps,
            generation: this.generation,
          };
          let action = 0;
          try {
            const raw = this.policyFn(masked, (inp) => net.forward(inp), ctx);
            action = Math.max(0, Math.min(numActions - 1, Math.floor(Number(raw) || 0)));
          } catch {
            break;
          }
          res = env.step(action);
        }
        obs = res.observation;
        done = res.done;
        steps++;
      }
      scores.push(env.getScore());
    }

    const avgScore = Number(
      (scores.reduce((a, b) => a + b, 0) / Math.max(1, scores.length)).toFixed(1)
    );
    return {
      avgScore,
      minScore: Math.min(...scores),
      maxScore: Math.max(...scores),
      scores,
    };
  }

  /** Executes `ticks` simulation steps across all active slots. */
  tick(ticks = 1): void {
    if (this.runtimeError) return;
    for (let t = 0; t < ticks; t++) {
      if (this.config.algorithm === 'ga') {
        this.stepGA();
      } else {
        this.stepDQN();
      }
      if (this.runtimeError) break;
    }
  }

  private stepGA(): void {
    let aliveCount = 0;
    const numActions = this.game.actionLabels.length;

    for (let i = 0; i < this.slots.length; i++) {
      const slot = this.slots[i];
      if (slot.done) continue;

      const ctx: AgentContext = {
        algorithm: 'ga',
        epsilon: 0,
        numActions,
        step: slot.steps,
        generation: this.generation,
      };

      let action = 0;
      let res: GameStepResult;
      if (this.afterstateMode && slot.env.getAfterstates && slot.env.stepAfterstate) {
        const cands = slot.env.getAfterstates();
        let bestIdx = 0;
        let bestVal = -Infinity;
        for (let c = 0; c < cands.length; c++) {
          const v = slot.net.forwardRaw(this.transformObservation(cands[c], slot.prevState))[0] ?? -Infinity;
          if (v > bestVal) {
            bestVal = v;
            bestIdx = c;
          }
        }
        if (cands[bestIdx]) {
          slot.net.forward(this.transformObservation(cands[bestIdx], slot.prevState));
        }
        action = bestIdx;
        slot.lastOutputs = Array.from(
          slot.net.lastActivations[slot.net.lastActivations.length - 1]
        );
        if (slot.actions.length < MAX_REPLAY_ACTIONS) slot.actions.push(action);
        res = slot.env.stepAfterstate(bestIdx);
      } else {
        const maskedObs = this.transformObservation(slot.lastObs, slot.prevState);
        try {
          const raw = this.policyFn(maskedObs, (inp) => slot.net.forward(inp), ctx);
          action = Math.max(0, Math.min(numActions - 1, Math.floor(Number(raw) || 0)));
        } catch (e) {
          this.runtimeError = `Laufzeitfehler in agent.js: ${(e as Error).message}`;
          return;
        }

        slot.lastOutputs = Array.from(
          slot.net.lastActivations[slot.net.lastActivations.length - 1]
        );
        if (slot.actions.length < MAX_REPLAY_ACTIONS) {
          slot.actions.push(action);
        }

        res = slot.env.step(action);
      }
      const nextState = slot.env.getStateSummary();

      let reward = 0;
      try {
        const rawR = this.rewardFn(slot.prevState, nextState, action, res.events);
        if (typeof rawR !== 'number' || !Number.isFinite(rawR)) {
          this.runtimeError = `NaN/Infinity in reward.js! Rückgabewert war: ${String(rawR)} — Training zum Schutz der Gewichte gestoppt.`;
          return;
        }
        reward = Math.max(-1000, Math.min(1000, rawR));
      } catch (e) {
        this.runtimeError = `Laufzeitfehler in reward.js: ${(e as Error).message}`;
        return;
      }

      slot.prevState = nextState;
      slot.lastObs = res.observation;
      slot.fitness += reward;
      slot.score = res.score;
      slot.steps++;
      slot.done = res.done;
      this.totalSteps++;

      if (!slot.done) aliveCount++;
    }

    if (aliveCount === 0) {
      this.evolveGeneration();
    }
  }

  private evolveGeneration(): void {
    // Sort descending by fitness
    const ranked = [...this.slots].sort((a, b) => b.fitness - a.fitness);
    const best = ranked[0];
    const avgFitness =
      ranked.reduce((acc, s) => acc + s.fitness, 0) / Math.max(1, ranked.length);
    const avgScore = Number(
      (ranked.reduce((acc, s) => acc + s.score, 0) / Math.max(1, ranked.length)).toFixed(1)
    );
    this.lastGenBestScore = best.score;
    this.lastGenAvgScore = avgScore;
    this.lastGenBestNet = best.net.clone();
    this.refreshSelfPlayOpponent(best.net);

    const isNewRecord = best.fitness > this.bestFitnessEver || best.score > this.bestScoreEver;
    if (best.fitness > this.bestFitnessEver) {
      this.bestFitnessEver = best.fitness;
      this.bestNet = best.net.clone();
      this.stagnationGens = 0;
    } else {
      this.stagnationGens++;
    }
    if (best.score > this.bestScoreEver) {
      this.bestScoreEver = best.score;
      this.stagnationGens = 0;
    }

    // Adaptive Auto-Tune (self-damping + pulsed plateau kick)
    if (this.config.ga.autoTopology && this.stagnationGens >= 20) {
      this.autoTopologyStep();
    }
    const { mutRate, mutStr, injectFresh } = this.computeAdaptiveMutation(best.score, avgScore);

    this.metrics.push({
      step: this.generation,
      bestFitness: Number(best.fitness.toFixed(2)),
      avgFitness: Number(avgFitness.toFixed(2)),
      bestScore: best.score,
      avgScore,
    });
    if (this.metrics.length > 250) this.metrics.shift();

    // Save milestone replays for parallel Replay Race!
    const isMilestone =
      this.generation === 1 ||
      this.generation === 3 ||
      this.generation === 5 ||
      this.generation === 10 ||
      this.generation % 15 === 0 ||
      isNewRecord;

    if (isMilestone && best.actions.length > 5) {
      this.pushReplay({
        id: `ga-g${this.generation}-${Date.now()}`,
        label: `Gen ${this.generation}${isNewRecord ? ' ★' : ''}`,
        generation: this.generation,
        algorithm: 'ga',
        seed: best.seed,
        score: best.score,
        fitness: Number(best.fitness.toFixed(1)),
        actions: [...best.actions],
        timestamp: Date.now(),
      });
    }

    // Build next population
    const pop = this.slots.length;
    const eliteCount = Math.max(1, Math.min(pop - 1, this.config.ga.eliteCount));
    const nextNets: NeuralNetwork[] = [];

    for (let i = 0; i < eliteCount; i++) {
      nextNets.push(ranked[i].net.clone());
    }

    const tSize = Math.max(2, Math.min(10, this.config.ga.tournamentSize ?? 4));
    const tournamentPick = (): NeuralNetwork => {
      let winner = ranked[Math.floor(Math.random() * ranked.length)];
      for (let k = 1; k < tSize; k++) {
        const cand = ranked[Math.floor(Math.random() * ranked.length)];
        if (cand.fitness > winner.fitness) winner = cand;
      }
      return winner.net;
    };

    // Optional fresh immigrants when Auto-Tune breaks a plateau
    const { sizes, activations } = this.buildLayerSpec();
    for (let f = 0; f < injectFresh && nextNets.length < pop; f++) {
      nextNets.push(new NeuralNetwork(sizes, activations));
    }

    while (nextNets.length < pop) {
      const parentA = tournamentPick();
      let child: NeuralNetwork;
      if (Math.random() < this.config.ga.crossoverRate) {
        const parentB = tournamentPick();
        child = NeuralNetwork.crossover(parentA, parentB);
      } else {
        child = parentA.clone();
      }
      child.mutate(mutRate, mutStr);
      nextNets.push(child);
    }

    this.generation++;
    const baseSeed = this.seedCounter++;
    for (let i = 0; i < pop; i++) {
      const env = this.slots[i].env;
      const seed = baseSeed + (i % 4);
      const init = env.reset(seed, this.maxStepsPerRun);
      const net = nextNets[i];
      const out = net.forward(init.observation);
      this.slots[i] = {
        env,
        net,
        fitness: 0,
        score: 0,
        steps: 0,
        done: false,
        seed,
        prevState: env.getStateSummary(),
        actions: [],
        lastObs: init.observation,
        lastOutputs: out,
      };
    }
  }

  private stepDQN(): void {
    const qNet = this.qNet!;
    const targetNet = this.targetNet!;
    const numActions = this.game.actionLabels.length;
    const dqnCfg = this.config.dqn;

    for (let i = 0; i < this.slots.length; i++) {
      const slot = this.slots[i];
      const ctx: AgentContext = {
        algorithm: 'dqn',
        epsilon: i === 0 ? Math.max(0.02, this.epsilon * 0.5) : this.epsilon, // Slot 0 is greedier to watch!
        numActions,
        step: slot.steps,
        generation: this.episode,
      };

      let action = 0;
      const maskedObs = this.transformObservation(slot.lastObs, slot.prevState);
      try {
        const raw = this.policyFn(maskedObs, (inp) => qNet.forward(inp), ctx);
        action = Math.max(0, Math.min(numActions - 1, Math.floor(Number(raw) || 0)));
      } catch (e) {
        this.runtimeError = `Laufzeitfehler in agent.js: ${(e as Error).message}`;
        return;
      }

      slot.lastOutputs = Array.from(qNet.lastActivations[qNet.lastActivations.length - 1]);
      if (slot.actions.length < MAX_REPLAY_ACTIONS) {
        slot.actions.push(action);
      }

      const prevObs = slot.lastObs;
      const res = slot.env.step(action);
      const nextState = slot.env.getStateSummary();

      let reward = 0;
      try {
        const rawR = this.rewardFn(slot.prevState, nextState, action, res.events);
        if (typeof rawR !== 'number' || !Number.isFinite(rawR)) {
          this.runtimeError = `NaN/Infinity in reward.js! Rückgabewert war: ${String(rawR)} — Training zum Schutz der Gewichte gestoppt.`;
          return;
        }
        reward = Math.max(-1000, Math.min(1000, rawR));
      } catch (e) {
        this.runtimeError = `Laufzeitfehler in reward.js: ${(e as Error).message}`;
        return;
      }

      // Store transition in circular replay buffer
      const transition: ReplayTransition = {
        state: prevObs,
        action,
        reward,
        nextState: res.observation,
        done: res.done,
      };
      if (this.replayBuffer.length < dqnCfg.replayBufferSize) {
        this.replayBuffer.push(transition);
      } else {
        this.replayBuffer[this.replayCursor] = transition;
        this.replayCursor = (this.replayCursor + 1) % dqnCfg.replayBufferSize;
      }

      slot.prevState = nextState;
      slot.lastObs = res.observation;
      slot.fitness += reward;
      slot.score = res.score;
      slot.steps++;
      this.totalSteps++;
      this.dqnSteps++;

      // Train mini-batch with Double DQN + real Adam backpropagation + Polyak Soft Target Update
      if (
        this.replayBuffer.length >= dqnCfg.batchSize &&
        this.dqnSteps % Math.max(1, dqnCfg.trainEverySteps) === 0
      ) {
        const inputs: number[][] = [];
        const actions: number[] = [];
        const targets: number[] = [];
        for (let b = 0; b < dqnCfg.batchSize; b++) {
          const idx = Math.floor(Math.random() * this.replayBuffer.length);
          const tr = this.replayBuffer[idx];
          let target = tr.reward;
          if (!tr.done) {
            // Double DQN: online qNet picks best action, targetNet evaluates its Q-value!
            const onlineNextQ = qNet.forward(tr.nextState);
            let bestNextAct = 0;
            let bestOnlineVal = -Infinity;
            for (let a = 0; a < onlineNextQ.length; a++) {
              if (onlineNextQ[a] > bestOnlineVal) {
                bestOnlineVal = onlineNextQ[a];
                bestNextAct = a;
              }
            }
            const targetNextQ = targetNet.forward(tr.nextState);
            target += dqnCfg.gamma * (targetNextQ[bestNextAct] ?? 0);
          }
          inputs.push(tr.state);
          actions.push(tr.action);
          targets.push(target);
        }
        this.lastLoss = qNet.trainDQNBatch(inputs, actions, targets, dqnCfg.learningRate);
        // Smooth Polyak Averaging (tau = 0.008) prevents sudden Q-value jumps
        targetNet.softUpdateFrom(qNet, 0.008);
      }

      if (res.done) {
        const isRecord = slot.fitness > this.bestFitnessEver || slot.score > this.bestScoreEver;
        if (slot.fitness > this.bestFitnessEver) {
          this.bestFitnessEver = slot.fitness;
          this.bestNet = qNet.clone();
        }
        if (slot.score > this.bestScoreEver) {
          this.bestScoreEver = slot.score;
        }

        if (this.episode % 2 === 0 || isRecord) {
          this.metrics.push({
            step: this.episode,
            bestFitness: Number(slot.fitness.toFixed(2)),
            avgFitness: Number(slot.fitness.toFixed(2)),
            bestScore: slot.score,
            loss: Number(this.lastLoss.toFixed(4)),
            epsilon: Number(this.epsilon.toFixed(3)),
          });
          if (this.metrics.length > 250) this.metrics.shift();
        }

        if ((this.episode === 1 || this.episode % 20 === 0 || isRecord) && slot.actions.length > 5) {
          this.pushReplay({
            id: `dqn-e${this.episode}-${Date.now()}`,
            label: `Ep ${this.episode}${isRecord ? ' ★' : ''}`,
            generation: this.episode,
            algorithm: 'dqn',
            seed: slot.seed,
            score: slot.score,
            fitness: Number(slot.fitness.toFixed(1)),
            actions: [...slot.actions],
            timestamp: Date.now(),
          });
        }

        this.episode++;
        this.epsilon = Math.max(dqnCfg.epsilonMin, this.epsilon * dqnCfg.epsilonDecay);

        const nextSeed = this.seedCounter++;
        const init = slot.env.reset(nextSeed, this.maxStepsPerRun);
        slot.seed = nextSeed;
        slot.fitness = 0;
        slot.score = 0;
        slot.steps = 0;
        slot.done = false;
        slot.prevState = slot.env.getStateSummary();
        slot.lastObs = init.observation;
        slot.actions = [];
      }
    }
  }

  private pushReplay(r: RecordedReplay): void {
    this.replays.push(r);
    if (this.replays.length > 16) {
      // Keep the first (Gen 1 baseline!) + latest 15
      this.replays = [this.replays[0], ...this.replays.slice(-15)];
    }
  }

  getLeadSlotIndex(): number {
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < this.slots.length; i++) {
      const s = this.slots[i];
      const val = (s.done ? -1e6 : 0) + s.fitness;
      if (val > bestVal) {
        bestVal = val;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  applyMask(obs: number[]): number[] {
    if (this.sensorMask.length !== obs.length) return obs;
    return obs.map((v, i) => (this.sensorMask[i] ? v : 0));
  }

  getActiveNetworkSnapshot(slotIndex?: number): NetworkSnapshot | null {
    const idx = slotIndex ?? this.getLeadSlotIndex();
    const slot = this.slots[idx];
    if (!slot) return null;
    slot.net.forward(this.applyMask(slot.lastObs));
    return slot.net.getSnapshot();
  }

  getAliveCount(): number {
    let c = 0;
    for (const s of this.slots) if (!s.done) c++;
    return c;
  }

  getParamCount(): number {
    return this.slots[0]?.net.paramCount() ?? 0;
  }

  exportModel(): SerializedModel | null {
    // ALWAYS save the living #1 winner of the most recent generation (lastGenBestNet) first
    // so a stale bestNet from an old reward scale can NEVER overwrite a live population on reload!
    const curSizes = this.slots[0]?.net.layerSizes.join(',');
    const liveMatches =
      this.lastGenBestNet && (!curSizes || this.lastGenBestNet.layerSizes.join(',') === curSizes);
    const bestMatches =
      this.bestNet && (!curSizes || this.bestNet.layerSizes.join(',') === curSizes);
    const net =
      (liveMatches ? this.lastGenBestNet : null) ??
      (bestMatches ? this.bestNet : null) ??
      this.slots[0]?.net;
    if (!net) return null;
    // Downsample metrics to max 200 points so localStorage stays compact
    let compactMetrics = this.metrics;
    if (this.metrics.length > 200) {
      const out = [];
      const stride = (this.metrics.length - 1) / 199;
      for (let i = 0; i < 200; i++) {
        out.push(this.metrics[Math.min(this.metrics.length - 1, Math.round(i * stride))]);
      }
      compactMetrics = out;
    }
    return {
      version: 1,
      gameId: this.game.id,
      algorithm: this.config.algorithm,
      architecture: this.config,
      weights: net.serialize(),
      bestScore: this.bestScoreEver,
      generation: this.config.algorithm === 'ga' ? this.generation : this.episode,
      totalSteps: this.totalSteps,
      bestFitnessEver: Number.isFinite(this.bestFitnessEver) ? this.bestFitnessEver : 0,
      lastGenBestScore: this.lastGenBestScore,
      lastGenAvgScore: this.lastGenAvgScore,
      metrics: compactMetrics,
      afterstateMode: this.afterstateMode,
      selfPlay: this.selfPlay,
    };
  }

  importModel(model: SerializedModel): string | null {
    if (model.gameId !== this.game.id) {
      return `Modell gehört zu "${model.gameId}", nicht zu "${this.game.id}".`;
    }
    try {
      const loaded = NeuralNetwork.deserialize(model.weights);
      const expectedIn = this.game.inputLabels.length;
      const expectedOut = this.game.actionLabels.length;
      if (
        loaded.layerSizes[0] !== expectedIn ||
        loaded.layerSizes[loaded.layerSizes.length - 1] !== expectedOut
      ) {
        return `Modell-Topologie (${loaded.layerSizes[0]}→${loaded.layerSizes[loaded.layerSizes.length - 1]}) passt nicht zu den aktuellen Spiel-Sensoren (${expectedIn}→${expectedOut}).`;
      }
      this.bestNet = loaded.clone();
      this.lastGenBestNet = loaded.clone();
      this.bestScoreEver = model.bestScore ?? 0;
      // Reset fitness threshold on import so live evolution immediately updates bestNet under current reward.js
      this.bestFitnessEver = -Infinity;
      // Sync hiddenLayers config with the loaded model's actual layer sizes
      if (loaded.layerSizes.length >= 2) {
        const loadedHidden = loaded.layerSizes.slice(1, -1);
        this.config = {
          ...this.config,
          hiddenLayers: loadedHidden.map((u, idx) => ({
            units: u,
            activation: loaded.activations[idx] ?? 'tanh',
          })),
        };
      }
      if (typeof model.generation === 'number' && model.generation > 0) {
        if (this.config.algorithm === 'ga') this.generation = model.generation;
        else this.episode = model.generation;
      }
      if (typeof model.totalSteps === 'number') this.totalSteps = model.totalSteps;
      if (typeof model.lastGenBestScore === 'number') this.lastGenBestScore = model.lastGenBestScore;
      if (typeof model.lastGenAvgScore === 'number') this.lastGenAvgScore = model.lastGenAvgScore;
      if (Array.isArray(model.metrics) && model.metrics.length > 0) {
        this.metrics = model.metrics.map((m) => ({ ...m }));
      }
      if (typeof model.afterstateMode === 'boolean') {
        this.setAfterstateMode(model.afterstateMode);
      }
      if (typeof model.selfPlay === 'boolean') {
        this.setSelfPlay(model.selfPlay);
      }
      if (this.config.algorithm === 'ga') {
        const eliteKeep = Math.max(1, Math.min(this.slots.length - 1, this.config.ga.eliteCount));
        const restoreMutRate = Math.min(0.15, Math.max(0.01, this.config.ga.mutationRate));
        const restoreMutStr = Math.min(0.25, Math.max(0.015, this.config.ga.mutationStrength));
        const baseSeed = this.seedCounter++;
        for (let i = 0; i < this.slots.length; i++) {
          const slot = this.slots[i];
          slot.net = loaded.clone();
          if (i >= eliteKeep) slot.net.mutate(restoreMutRate, restoreMutStr);
          const seed = baseSeed + (i % 4);
          const init = slot.env.reset(seed, this.maxStepsPerRun);
          slot.seed = seed;
          slot.fitness = 0;
          slot.score = 0;
          slot.steps = 0;
          slot.done = false;
          slot.prevState = slot.env.getStateSummary();
          slot.lastObs = init.observation;
          slot.actions = [];
        }
      } else if (this.qNet && this.targetNet) {
        this.qNet.copyFrom(loaded);
        this.targetNet.copyFrom(loaded);
        this.epsilon = Math.max(this.config.dqn.epsilonMin, 0.1);
      }
      return null;
    } catch (e) {
      return `Import fehlgeschlagen: ${(e as Error).message}`;
    }
  }
}
