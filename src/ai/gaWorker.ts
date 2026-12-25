/// <reference lib="webworker" />
import { NeuralNetwork } from './neuralNet';
import {
  AgentContext,
  compileAgentCode,
  compileRewardCode,
  compileSensorsCode,
  PolicyFn,
  RewardFn,
  SensorsFn,
} from './sandbox';
import { ActivationType, GameEnvironment, GameId } from './types';
import { GAMES_REGISTRY } from '../games/registry';

export interface WorkerEvalTask {
  jobId: number;
  gameId: GameId;
  generation: number;
  layerSizes: number[];
  activations: ActivationType[];
  paramCount: number;
  rewardCode: string;
  agentCode: string;
  sensorsCode?: string;
  maxSteps: number | null;
  evalSeeds?: number;
  sensorMask: boolean[];
  /** Parallel arrays for zero-overhead chunk transfer */
  indices: number[];
  seeds: number[];
  /** Single contiguous Float32Array holding all agents' weights (transferred zero-copy!) */
  flatWeights: Float32Array;
  /** Optional Self-Play Hall-of-Fame opponent network */
  oppLayerSizes?: number[];
  oppActivations?: ActivationType[];
  oppWeights?: Float32Array;
  /** Optional Afterstate Value-Network mode */
  afterstateMode?: boolean;
}

export interface WorkerEvalResult {
  jobId: number;
  error?: string;
  totalSteps: number;
  results: {
    idx: number;
    seed: number;
    fitness: number;
    score: number;
    steps: number;
    actions?: number[];
  }[];
}

// Per-worker persistent caches (zero re-allocation between chunks & generations!)
let cachedRewardSrc = '';
let cachedRewardFn: RewardFn | null = null;
let cachedAgentSrc = '';
let cachedAgentFn: PolicyFn | null = null;
let cachedSensorsSrc = '';
let cachedSensorsFn: SensorsFn | null = null;
let cachedGameId: GameId | null = null;
let cachedEnv: GameEnvironment | null = null;
let cachedArchKey = '';
let cachedNet: NeuralNetwork | null = null;
let cachedOppArchKey = '';
let cachedOppNet: NeuralNetwork | null = null;
let maskedBuf: number[] = [];

self.onmessage = (e: MessageEvent<WorkerEvalTask>) => {
  const task = e.data;
  try {
    if (task.rewardCode !== cachedRewardSrc || !cachedRewardFn) {
      const r = compileRewardCode(task.rewardCode);
      if (r.error || !r.fn) throw new Error(r.error || 'reward.js Fehler');
      cachedRewardSrc = task.rewardCode;
      cachedRewardFn = r.fn;
    }
    if (task.agentCode !== cachedAgentSrc || !cachedAgentFn) {
      const a = compileAgentCode(task.agentCode);
      if (a.error || !a.fn) throw new Error(a.error || 'agent.js Fehler');
      cachedAgentSrc = task.agentCode;
      cachedAgentFn = a.fn;
    }
    const sensorsSrc = task.sensorsCode ?? '';
    if (sensorsSrc !== cachedSensorsSrc) {
      const s = compileSensorsCode(sensorsSrc);
      if (s.error) throw new Error(s.error);
      cachedSensorsSrc = sensorsSrc;
      cachedSensorsFn = s.fn;
    }

    const game = GAMES_REGISTRY[task.gameId];
    if (cachedGameId !== task.gameId || !cachedEnv) {
      cachedGameId = task.gameId;
      cachedEnv = game.createEnv();
    }

    const archKey = task.layerSizes.join(',') + '|' + task.activations.join(',');
    if (archKey !== cachedArchKey || !cachedNet) {
      cachedArchKey = archKey;
      cachedNet = new NeuralNetwork(task.layerSizes, task.activations);
    }

    const env = cachedEnv;
    const net = cachedNet;
    if (task.oppWeights && task.oppLayerSizes && task.oppActivations) {
      const oppKey = task.oppLayerSizes.join(',') + '|' + task.oppActivations.join(',');
      if (oppKey !== cachedOppArchKey || !cachedOppNet) {
        cachedOppArchKey = oppKey;
        cachedOppNet = new NeuralNetwork(task.oppLayerSizes, task.oppActivations);
      }
      cachedOppNet.unpackFlat(task.oppWeights, 0);
      env.setOpponentNet?.(cachedOppNet);
    } else {
      env.setOpponentNet?.(null);
    }
    const numActions = game.actionLabels.length;
    const rewardFn = cachedRewardFn;
    const policyFn = cachedAgentFn;
    const sensorsFn = cachedSensorsFn;
    const hasMask = task.sensorMask.some((v) => !v);
    const paramCount = task.paramCount;
    const flatWeights = task.flatWeights;

    const results: WorkerEvalResult['results'] = [];
    let totalSteps = 0;
    let bestLocalIdx = -1;
    let bestLocalFit = -Infinity;
    let bestLocalActions: number[] = [];

    // Zero-alloc forward callback passed to user's agent.js
    const forwardFn = (inp: number[]) => net.forwardRaw(inp) as unknown as number[];
    const ctx: AgentContext = {
      algorithm: 'ga',
      epsilon: 0,
      numActions,
      step: 0,
      generation: task.generation,
    };

    const evalSeeds = Math.max(1, Math.min(5, task.evalSeeds ?? 1));

    for (let aIdx = 0; aIdx < task.indices.length; aIdx++) {
      const idx = task.indices[aIdx];
      const baseSeed = task.seeds[aIdx];
      net.unpackFlat(flatWeights, aIdx * paramCount);

      let sumFitness = 0;
      let sumScore = 0;
      let sumSteps = 0;
      let bestEpFit = -Infinity;
      let bestEpSeed = baseSeed;
      let bestEpActions: number[] = [];

      for (let sIdx = 0; sIdx < evalSeeds; sIdx++) {
        const seed = baseSeed + sIdx * 131;
        // Hard 60,000-step safety cap prevents infinite-rally Pong/Pinball agents from deadlocking a worker!
        const safeStepLimit = task.maxSteps ?? 60000;
        const init = env.reset(seed, safeStepLimit);
        let obs = init.observation;
        let prevState = env.getStateSummary();
        let fitness = 0;
        let score = 0;
        let steps = 0;
        let done = init.done;
        const actions: number[] = [];

        while (!done && steps < safeStepLimit) {
          ctx.step = steps;
          let action = 0;
          let res;
          if (task.afterstateMode && env.getAfterstates && env.stepAfterstate) {
            const cands = env.getAfterstates();
            let bestIdx = 0;
            let bestVal = -Infinity;
            for (let c = 0; c < cands.length; c++) {
              let inp = cands[c];
              if (hasMask) {
                if (maskedBuf.length !== inp.length) maskedBuf = new Array(inp.length);
                for (let m = 0; m < inp.length; m++) maskedBuf[m] = task.sensorMask[m] ? inp[m] : 0;
                inp = maskedBuf;
              }
              if (sensorsFn) {
                const tr = sensorsFn(inp, prevState);
                if (Array.isArray(tr) && tr.length === cands[c].length) inp = tr;
              }
              const v = net.forwardRaw(inp)[0] ?? -Infinity;
              if (v > bestVal) {
                bestVal = v;
                bestIdx = c;
              }
            }
            action = bestIdx;
            if (actions.length < 8000) actions.push(action);
            res = env.stepAfterstate(bestIdx);
          } else {
            let inputObs = obs;
            if (hasMask) {
              if (maskedBuf.length !== obs.length) maskedBuf = new Array(obs.length);
              for (let m = 0; m < obs.length; m++) {
                maskedBuf[m] = task.sensorMask[m] ? obs[m] : 0;
              }
              inputObs = maskedBuf;
            }
            if (sensorsFn) {
              const transformed = sensorsFn(inputObs, prevState);
              if (Array.isArray(transformed) && transformed.length === obs.length) {
                inputObs = transformed;
              }
            }

            const raw = policyFn(inputObs, forwardFn, ctx);
            action = Math.max(0, Math.min(numActions - 1, Math.floor(Number(raw) || 0)));
            if (actions.length < 8000) actions.push(action);
            res = env.step(action);
          }
          const nextState = env.getStateSummary();
          const rawR = rewardFn(prevState, nextState, action, res.events);
          if (typeof rawR !== 'number' || !Number.isFinite(rawR)) {
            throw new Error(`NaN/Infinity in reward.js (Wert: ${String(rawR)})`);
          }
          const r = Math.max(-1000, Math.min(1000, rawR));

          prevState = nextState;
          obs = res.observation;
          fitness += r;
          score = res.score;
          steps++;
          done = res.done;
        }

        sumFitness += fitness;
        sumScore += score;
        sumSteps += steps;
        if (fitness > bestEpFit) {
          bestEpFit = fitness;
          bestEpSeed = seed;
          bestEpActions = actions;
        }
      }

      const avgFit = sumFitness / evalSeeds;
      const avgScore = Math.round(sumScore / evalSeeds);
      totalSteps += sumSteps;
      if (avgFit > bestLocalFit) {
        bestLocalFit = avgFit;
        bestLocalIdx = results.length;
        bestLocalActions = bestEpActions;
      }
      results.push({ idx, seed: bestEpSeed, fitness: avgFit, score: avgScore, steps: sumSteps });
    }

    if (bestLocalIdx >= 0) {
      results[bestLocalIdx].actions = bestLocalActions;
    }

    const out: WorkerEvalResult = { jobId: task.jobId, totalSteps, results };
    self.postMessage(out);
  } catch (err) {
    const out: WorkerEvalResult = {
      jobId: task.jobId,
      error: (err as Error).message,
      totalSteps: 0,
      results: [],
    };
    self.postMessage(out);
  }
};
