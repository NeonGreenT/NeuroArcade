/// <reference lib="webworker" />
import { NeuralNetwork } from './neuralNet';
import { AgentContext, compileAgentCode, compileRewardCode, compileSensorsCode } from './sandbox';
import { ActivationType, ArchitectureConfig, GameId } from './types';
import { GAMES_REGISTRY } from '../games/registry';

export interface HPOTrialTask {
  runId: number;
  trialId: number;
  gameId: GameId;
  generations: number;
  maxStepsPerRun: number;
  valSeeds: number;
  config: ArchitectureConfig;
  rewardCode: string;
  agentCode: string;
  sensorsCode?: string;
  sensorMask: boolean[];
  baseSeed: number;
}

export interface HPOTrialResult {
  runId: number;
  trialId: number;
  config: ArchitectureConfig;
  trainBestScore: number;
  trainBestFitness: number;
  valAvgScore: number;
  valMinScore: number;
  valMaxScore: number;
  totalSteps: number;
  durationMs: number;
  bestWeights?: {
    layerSizes: number[];
    activations: ActivationType[];
    weights: number[][];
    biases: number[][];
  };
  error?: string;
}

self.onmessage = (e: MessageEvent<HPOTrialTask>) => {
  const task = e.data;
  const t0 = performance.now();

  try {
    const rewRes = compileRewardCode(task.rewardCode);
    if (rewRes.error || !rewRes.fn) throw new Error(rewRes.error || 'reward.js Fehler');
    const agRes = compileAgentCode(task.agentCode);
    if (agRes.error || !agRes.fn) throw new Error(agRes.error || 'agent.js Fehler');
    const sensRes = compileSensorsCode(task.sensorsCode);
    if (sensRes.error) throw new Error(sensRes.error);

    const rewardFn = rewRes.fn;
    const policyFn = agRes.fn;
    const sensorsFn = sensRes.fn;
    const game = GAMES_REGISTRY[task.gameId];
    const env = game.createEnv();
    const numActions = game.actionLabels.length;
    const inSize = game.inputLabels.length;
    const hasMask = task.sensorMask.some((v) => !v);
    const maskedBuf = new Array<number>(inSize);

    const cfg = task.config;
    const sizes = [inSize, ...cfg.hiddenLayers.map((l) => l.units), numActions];
    const acts: ActivationType[] = [
      ...cfg.hiddenLayers.map((l) => l.activation),
      cfg.outputActivation,
    ];

    const popSize = Math.max(12, Math.min(180, cfg.ga.populationSize));
    let nets = Array.from({ length: popSize }, () => new NeuralNetwork(sizes, acts));

    let bestFitnessEver = -Infinity;
    let bestScoreEver = 0;
    let bestNet = nets[0].clone();
    let stagnation = 0;
    let totalSteps = 0;

    const evalOne = (net: NeuralNetwork, seed: number, gen: number, maxSteps: number) => {
      const init = env.reset(seed, maxSteps);
      let obs = init.observation;
      let prevState = env.getStateSummary();
      let fitness = 0;
      let score = 0;
      let steps = 0;
      let done = init.done;
      const forwardFn = (inp: number[]) => net.forwardRaw(inp) as unknown as number[];
      const ctx: AgentContext = {
        algorithm: 'ga',
        epsilon: 0,
        numActions,
        step: 0,
        generation: gen,
      };

      while (!done) {
        ctx.step = steps;
        let inp = obs;
        if (hasMask) {
          for (let m = 0; m < inSize; m++) maskedBuf[m] = task.sensorMask[m] ? obs[m] : 0;
          inp = maskedBuf;
        }
        if (sensorsFn) {
          const tr = sensorsFn(inp, prevState);
          if (Array.isArray(tr) && tr.length === inSize) inp = tr;
        }
        const raw = policyFn(inp, forwardFn, ctx);
        const action = Math.max(0, Math.min(numActions - 1, Math.floor(Number(raw) || 0)));
        const res = env.step(action);
        const nextState = env.getStateSummary();
        const rawR = rewardFn(prevState, nextState, action, res.events);
        const r =
          typeof rawR === 'number' && Number.isFinite(rawR)
            ? Math.max(-1000, Math.min(1000, rawR))
            : 0;
        prevState = nextState;
        obs = res.observation;
        fitness += r;
        score = res.score;
        steps++;
        done = res.done;
      }
      totalSteps += steps;
      return { fitness, score };
    };

    for (let gen = 1; gen <= task.generations; gen++) {
      const scored = new Array<{ net: NeuralNetwork; fitness: number; score: number }>(popSize);
      const genSeedBase = task.baseSeed + gen * 13;

      for (let i = 0; i < popSize; i++) {
        const res = evalOne(nets[i], genSeedBase + (i % 4), gen, task.maxStepsPerRun);
        scored[i] = { net: nets[i], fitness: res.fitness, score: res.score };
      }

      scored.sort((a, b) => b.fitness - a.fitness);
      const best = scored[0];
      if (best.fitness > bestFitnessEver) {
        bestFitnessEver = best.fitness;
        bestNet = best.net.clone();
        stagnation = 0;
      } else {
        stagnation++;
      }
      if (best.score > bestScoreEver) {
        bestScoreEver = best.score;
        stagnation = 0;
      }

      if (gen === task.generations) break;

      // Adaptive Auto-Tune inside trial if enabled
      let mutRate = cfg.ga.mutationRate;
      let mutStr = cfg.ga.mutationStrength;
      let injectFresh = 0;
      if (cfg.ga.autoTune) {
        if (stagnation >= 8) {
          mutRate = Math.min(0.6, cfg.ga.mutationRate * 1.85);
          mutStr = Math.min(1.1, cfg.ga.mutationStrength * 1.7);
          injectFresh = Math.max(2, Math.floor(popSize * 0.12));
        } else if (stagnation <= 2 && gen > 6) {
          mutRate = Math.max(0.03, cfg.ga.mutationRate * 0.72);
          mutStr = Math.max(0.06, cfg.ga.mutationStrength * 0.68);
        }
      }

      const eliteCount = Math.max(1, Math.min(popSize - 1, cfg.ga.eliteCount));
      const nextNets: NeuralNetwork[] = [];
      for (let i = 0; i < eliteCount; i++) nextNets.push(scored[i].net.clone());
      for (let f = 0; f < injectFresh && nextNets.length < popSize; f++) {
        nextNets.push(new NeuralNetwork(sizes, acts));
      }

      const tSize = Math.max(2, Math.min(10, cfg.ga.tournamentSize ?? 4));
      const pick = () => {
        let win = scored[Math.floor(Math.random() * popSize)];
        for (let k = 1; k < tSize; k++) {
          const cand = scored[Math.floor(Math.random() * popSize)];
          if (cand.fitness > win.fitness) win = cand;
        }
        return win.net;
      };

      while (nextNets.length < popSize) {
        const pA = pick();
        const child =
          Math.random() < cfg.ga.crossoverRate ? NeuralNetwork.crossover(pA, pick()) : pA.clone();
        child.mutate(mutRate, mutStr);
        nextNets.push(child);
      }
      nets = nextNets;
    }

    // Evaluate bestNet on N completely unseen validation seeds (generalization!)
    const numVal = Math.max(1, Math.min(15, task.valSeeds || 5));
    const valScores: number[] = [];
    for (let v = 0; v < numVal; v++) {
      const r = evalOne(bestNet, 950000 + v * 131, task.generations, Math.max(2500, task.maxStepsPerRun));
      valScores.push(r.score);
    }
    const valAvg = Number((valScores.reduce((a, b) => a + b, 0) / valScores.length).toFixed(1));

    const out: HPOTrialResult = {
      runId: task.runId,
      trialId: task.trialId,
      config: cfg,
      trainBestScore: bestScoreEver,
      trainBestFitness: Number(bestFitnessEver.toFixed(1)),
      valAvgScore: valAvg,
      valMinScore: Math.min(...valScores),
      valMaxScore: Math.max(...valScores),
      totalSteps,
      durationMs: Math.round(performance.now() - t0),
      bestWeights: bestNet.serialize(),
    };
    self.postMessage(out);
  } catch (err) {
    const out: HPOTrialResult = {
      runId: task.runId,
      trialId: task.trialId,
      config: task.config,
      trainBestScore: 0,
      trainBestFitness: 0,
      valAvgScore: 0,
      valMinScore: 0,
      valMaxScore: 0,
      totalSteps: 0,
      durationMs: Math.round(performance.now() - t0),
      error: (err as Error).message,
    };
    self.postMessage(out);
  }
};
