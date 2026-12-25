import { NeuralNetwork } from './neuralNet';
import { TrainingEngine } from './trainer';
import { AIBlueprintFiles } from './types';
import { WorkerEvalResult, WorkerEvalTask } from './gaWorker';

/**
 * High-Throughput Multi-Core Web Worker Pool for Neuroevolution (GA):
 * - Up to 11 parallel CPU threads (leaves 1 thread for 60 FPS UI on 12-thread CPUs)
 * - Dynamic Work-Stealing Queue (small chunks prevent straggler cores!)
 * - Zero-Copy Transferable flat Float32Array weights
 * - MessageChannel scheduler (eliminates 4ms HTML5 setTimeout clamp!)
 */
export class MultiCoreGAPool {
  workerCount: number;
  private workers: Worker[] = [];
  private active = false;
  private jobId = 0;
  private seedCounter = 50000;
  private nextGenChannel: MessageChannel | null = null;
  private pendingDispatch: (() => void) | null = null;
  private watchdogTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(requestedWorkers?: number) {
    const hw = typeof navigator !== 'undefined' ? Math.max(2, navigator.hardwareConcurrency || 4) : 4;
    const autoCount = Math.max(1, Math.min(16, hw > 2 ? hw - 1 : 1));
    this.workerCount = requestedWorkers
      ? Math.max(1, Math.min(hw, requestedWorkers))
      : autoCount;
    if (typeof MessageChannel !== 'undefined') {
      this.nextGenChannel = new MessageChannel();
      this.nextGenChannel.port1.onmessage = () => {
        const fn = this.pendingDispatch;
        this.pendingDispatch = null;
        if (fn && this.active) fn();
      };
    }
  }

  /** Dynamically resizes the worker pool for any CPU (2 to 32+ threads) */
  setWorkerCount(count: number): void {
    const hw = typeof navigator !== 'undefined' ? Math.max(2, navigator.hardwareConcurrency || 4) : 4;
    const clamped = Math.max(1, Math.min(hw, count));
    if (clamped === this.workerCount) return;
    const wasActive = this.active;
    this.dispose();
    this.workerCount = clamped;
    this.active = wasActive;
  }

  private scheduleImmediate(fn: () => void): void {
    if (this.nextGenChannel) {
      this.pendingDispatch = fn;
      this.nextGenChannel.port2.postMessage(null);
    } else {
      setTimeout(fn, 0);
    }
  }

  private ensureWorkers(): void {
    if (this.workers.length > 0) return;
    for (let i = 0; i < this.workerCount; i++) {
      this.workers.push(new Worker(new URL('./gaWorker.ts', import.meta.url), { type: 'module' }));
    }
  }

  start(
    engine: TrainingEngine,
    files: AIBlueprintFiles,
    onGenerationDone: () => void,
    onError: (msg: string) => void
  ): void {
    this.ensureWorkers();
    this.active = true;
    this.dispatchGeneration(engine, files, onGenerationDone, onError);
  }

  stop(): void {
    const wasActive = this.active;
    this.active = false;
    this.pendingDispatch = null;
    this.jobId++;
    if (this.watchdogTimer !== null) {
      clearTimeout(this.watchdogTimer);
      this.watchdogTimer = null;
    }
    // Terminate in-flight workers on stop so a hung/slow worker can NEVER block a subsequent Multi-Core run!
    if (wasActive && this.workers.length > 0) {
      for (const w of this.workers) w.terminate();
      this.workers = [];
    }
  }

  dispose(): void {
    this.stop();
    for (const w of this.workers) w.terminate();
    this.workers = [];
  }

  private dispatchGeneration(
    engine: TrainingEngine,
    files: AIBlueprintFiles,
    onGenerationDone: () => void,
    onError: (msg: string) => void
  ): void {
    if (!this.active || engine.config.algorithm !== 'ga') return;

    const currentJob = ++this.jobId;
    if (this.watchdogTimer !== null) clearTimeout(this.watchdogTimer);
    // Watchdog timeout (25s): kills hung workers if user code contains while(true) inside reward.js / sensors.js!
    this.watchdogTimer = setTimeout(() => {
      if (this.active && this.jobId === currentJob) {
        this.stop();
        onError(
          'Watchdog-Timeout (25s): Ein Worker hat nicht geantwortet (Endlosschleife in reward.js / sensors.js / agent.js?). Multi-Core wurde sicher gestoppt.'
        );
      }
    }, 25000);
    const pop = engine.slots.length;
    const baseSeed = this.seedCounter++;
    const sampleNet = engine.slots[0].net;
    const paramCount = sampleNet.paramCount();
    const sensorMask = [...engine.sensorMask];

    // Dynamic Work-Stealing Queue: small chunks (~2–6 agents) so idle cores immediately steal remaining work!
    const chunkSize = Math.max(2, Math.min(6, Math.ceil(pop / (this.workers.length * 4))));
    let nextCursor = 0;
    let completedAgents = 0;
    let genSteps = 0;
    const allResults: WorkerEvalResult['results'] = [];

    const sendNextChunk = (worker: Worker) => {
      if (!this.active || nextCursor >= pop) return;
      const start = nextCursor;
      const end = Math.min(pop, start + chunkSize);
      nextCursor = end;
      const count = end - start;

      const indices: number[] = new Array(count);
      const seeds: number[] = new Array(count);
      const flatWeights = new Float32Array(count * paramCount);

      const evalSeeds = Math.max(1, Math.min(5, engine.config.ga.evalSeeds ?? 1));
      for (let k = 0; k < count; k++) {
        const idx = start + k;
        indices[k] = idx;
        // When evalSeeds > 1, every agent gets the EXACT same set of seeds (100% fair exam!)
        seeds[k] = evalSeeds > 1 ? baseSeed : baseSeed + (idx % 4);
        engine.slots[idx].net.packFlat(flatWeights, k * paramCount);
      }

      const oppNet = engine.selfPlay ? engine.opponentNet : null;
      let oppWeights: Float32Array | undefined;
      if (oppNet) {
        oppWeights = new Float32Array(oppNet.paramCount());
        oppNet.packFlat(oppWeights, 0);
      }

      const task: WorkerEvalTask = {
        jobId: currentJob,
        gameId: engine.game.id,
        generation: engine.generation,
        layerSizes: sampleNet.layerSizes,
        activations: sampleNet.activations,
        paramCount,
        rewardCode: files.rewardCode,
        agentCode: files.agentCode,
        sensorsCode: files.sensorsCode,
        maxSteps: engine.maxStepsPerRun,
        evalSeeds,
        sensorMask,
        indices,
        seeds,
        flatWeights,
        oppLayerSizes: oppNet?.layerSizes,
        oppActivations: oppNet?.activations,
        oppWeights,
        afterstateMode: engine.afterstateMode,
      };
      // Zero-copy transfer of the Float32Array buffer(s) to the worker!
      const transfers: Transferable[] = [flatWeights.buffer];
      if (oppWeights) transfers.push(oppWeights.buffer);
      worker.postMessage(task, transfers);
    };

    for (const worker of this.workers) {
      worker.onmessage = (ev: MessageEvent<WorkerEvalResult>) => {
        if (!this.active || ev.data.jobId !== currentJob) return;
        if (ev.data.error) {
          this.stop();
          onError(ev.data.error);
          return;
        }
        genSteps += ev.data.totalSteps;
        allResults.push(...ev.data.results);
        completedAgents += ev.data.results.length;

        if (nextCursor < pop) {
          sendNextChunk(worker);
        } else if (completedAgents >= pop) {
          if (this.watchdogTimer !== null) {
            clearTimeout(this.watchdogTimer);
            this.watchdogTimer = null;
          }
          this.applyResultsAndEvolve(engine, allResults, genSteps);
          onGenerationDone();
          if (this.active) {
            this.scheduleImmediate(() =>
              this.dispatchGeneration(engine, files, onGenerationDone, onError)
            );
          }
        }
      };

      // Kick off initial chunk on every worker
      if (nextCursor < pop) {
        sendNextChunk(worker);
      }
    }
  }

  private applyResultsAndEvolve(
    engine: TrainingEngine,
    results: WorkerEvalResult['results'],
    genSteps: number
  ): void {
    engine.totalSteps += genSteps;

    const ranked = results
      .map((r) => ({ ...r, net: engine.slots[r.idx].net }))
      .sort((a, b) => b.fitness - a.fitness);

    const best = ranked[0];
    if (!best) return;

    const avgFitness =
      ranked.reduce((acc, r) => acc + r.fitness, 0) / Math.max(1, ranked.length);
    const avgScore = Number(
      (ranked.reduce((acc, r) => acc + r.score, 0) / Math.max(1, ranked.length)).toFixed(1)
    );
    engine.lastGenBestScore = best.score;
    engine.lastGenAvgScore = avgScore;
    engine.lastGenBestNet = best.net.clone();
    engine.refreshSelfPlayOpponent(best.net);

    const isNewRecord = best.fitness > engine.bestFitnessEver || best.score > engine.bestScoreEver;
    if (best.fitness > engine.bestFitnessEver) {
      engine.bestFitnessEver = best.fitness;
      engine.bestNet = best.net.clone();
      engine.stagnationGens = 0;
    } else {
      engine.stagnationGens++;
    }
    if (best.score > engine.bestScoreEver) {
      engine.bestScoreEver = best.score;
      engine.stagnationGens = 0;
    }

    // Adaptive Auto-Tune (self-damping + pulsed plateau kick)
    const { mutRate, mutStr, injectFresh } = engine.computeAdaptiveMutation(best.score, avgScore);

    engine.metrics.push({
      step: engine.generation,
      bestFitness: Number(best.fitness.toFixed(2)),
      avgFitness: Number(avgFitness.toFixed(2)),
      bestScore: best.score,
      avgScore,
    });
    if (engine.metrics.length > 250) engine.metrics.shift();

    const isMilestone =
      engine.generation === 1 ||
      engine.generation === 3 ||
      engine.generation === 5 ||
      engine.generation === 10 ||
      engine.generation % 15 === 0 ||
      isNewRecord;

    if (isMilestone && best.actions && best.actions.length > 5) {
      engine.replays.push({
        id: `ga-mc-g${engine.generation}-${Date.now()}`,
        label: `Gen ${engine.generation}${isNewRecord ? ' ★' : ''}`,
        generation: engine.generation,
        algorithm: 'ga',
        seed: best.seed,
        score: best.score,
        fitness: Number(best.fitness.toFixed(1)),
        actions: best.actions,
        timestamp: Date.now(),
      });
      if (engine.replays.length > 16) {
        engine.replays = [engine.replays[0], ...engine.replays.slice(-15)];
      }
    }

    const pop = engine.slots.length;
    const eliteCount = Math.max(1, Math.min(pop - 1, engine.config.ga.eliteCount));
    const nextNets: NeuralNetwork[] = [];

    for (let i = 0; i < eliteCount; i++) {
      nextNets.push(ranked[i].net.clone());
    }

    const tSize = Math.max(2, Math.min(10, engine.config.ga.tournamentSize ?? 4));
    const tournamentPick = (): NeuralNetwork => {
      let winner = ranked[Math.floor(Math.random() * ranked.length)];
      for (let k = 1; k < tSize; k++) {
        const cand = ranked[Math.floor(Math.random() * ranked.length)];
        if (cand.fitness > winner.fitness) winner = cand;
      }
      return winner.net;
    };

    const sampleNet = engine.slots[0].net;
    for (let f = 0; f < injectFresh && nextNets.length < pop; f++) {
      nextNets.push(new NeuralNetwork(sampleNet.layerSizes, sampleNet.activations));
    }

    while (nextNets.length < pop) {
      const parentA = tournamentPick();
      let child: NeuralNetwork;
      if (Math.random() < engine.config.ga.crossoverRate) {
        const parentB = tournamentPick();
        child = NeuralNetwork.crossover(parentA, parentB);
      } else {
        child = parentA.clone();
      }
      child.mutate(mutRate, mutStr);
      nextNets.push(child);
    }

    engine.generation++;
    const nextSeedBase = this.seedCounter++;
    for (let i = 0; i < pop; i++) {
      const slot = engine.slots[i];
      const seed = nextSeedBase + (i % 4);
      const init = slot.env.reset(seed, engine.maxStepsPerRun);
      slot.net = nextNets[i];
      slot.seed = seed;
      slot.fitness = 0;
      slot.score = 0;
      slot.steps = 0;
      slot.done = false;
      slot.prevState = slot.env.getStateSummary();
      slot.lastObs = init.observation;
      slot.actions = [];
    }

    // Run bidirectional Auto-Topology (safe prune OR Net2Wider grow) AFTER nextNets are installed!
    if (engine.config.ga.autoTopology && engine.stagnationGens >= 20) {
      engine.autoTopologyStep();
    }
  }
}
