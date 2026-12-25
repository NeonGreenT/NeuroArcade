export type ActivationType = 'relu' | 'leakyRelu' | 'tanh' | 'sigmoid' | 'linear';
export type AlgorithmType = 'ga' | 'dqn';

export interface LayerSpec {
  units: number;
  activation: ActivationType;
}

export interface ArchitectureConfig {
  name: string;
  algorithm: AlgorithmType;
  hiddenLayers: LayerSpec[];
  outputActivation: ActivationType;
  /** Genetic Algorithm hyperparameters */
  ga: {
    populationSize: number;
    eliteCount: number;
    mutationRate: number;
    mutationStrength: number;
    crossoverRate: number;
    tournamentSize?: number;
    autoTune?: boolean;
    autoTopology?: boolean;
    /** Number of seeds averaged per agent per generation (1 = fast, 3-5 = fair exam & true convergence!) */
    evalSeeds?: number;
  };
  /** Deep Q-Network hyperparameters */
  dqn: {
    learningRate: number;
    gamma: number;
    epsilonStart: number;
    epsilonMin: number;
    epsilonDecay: number;
    batchSize: number;
    replayBufferSize: number;
    targetUpdateSteps: number;
    trainEverySteps: number;
  };
}

/** Strictly max 3 user-editable files per AI */
export interface AIBlueprintFiles {
  architectureJson: string;
  rewardCode: string;
  agentCode: string;
  /** Optional 4th Pro-File: custom sensor transformation / feature engineering */
  sensorsCode?: string;
}

export interface GameStepResult {
  observation: number[];
  done: boolean;
  score: number;
  events: Record<string, number | boolean>;
  info?: Record<string, number | string>;
}

export interface GameEnvironment {
  readonly id: GameId;
  readonly name: string;
  readonly inputLabels: string[];
  readonly actionLabels: string[];
  readonly width: number;
  readonly height: number;
  reset(seed?: number, maxSteps?: number | null): GameStepResult;
  step(action: number): GameStepResult;
  getObservation(): number[];
  getStateSummary(): Record<string, number | boolean>;
  getScore(): number;
  isDone(): boolean;
  render(ctx: CanvasRenderingContext2D, width: number, height: number, compact?: boolean): void;
  /** Optional keyboard mapping for manual play */
  mapKeyToAction?(pressedKeys: Set<string>, lastKey: string | null): number | null;
  /** Optional Self-Play hook: injects a neural network as the opposing player */
  setOpponentNet?(net: { forwardRaw(obs: number[]): Float32Array } | null): void;
  /** Optional Afterstate Value-Network hooks (e.g. Tetris placement evaluation) */
  getAfterstates?(): number[][];
  stepAfterstate?(choiceIdx: number): GameStepResult;
}

export type GameId = 'snake' | 'pong' | 'tetris' | 'pacman' | 'pinball' | 'billiard';

export interface SensorDoc {
  label: string;
  why: string;
  range: string;
}

export interface EventDoc {
  key: string;
  type: 'event' | 'state';
  description: string;
  example: string;
}

export interface GameMeta {
  id: GameId;
  name: string;
  tagline: string;
  difficulty: 'Einsteiger' | 'Mittel' | 'Fortgeschritten';
  accent: string;
  inputLabels: string[];
  actionLabels: string[];
  controlsHint: string;
  /** Capability flag: enables the Bot vs. Self-Play toggle in the Arena UI */
  supportsSelfPlay?: boolean;
  /** Capability flag: enables the Raw Actions vs. Afterstate Value-Network toggle */
  supportsAfterstate?: boolean;
  /** Optional indices of engineered/heuristic sensors for the didactic Raw vs. Engineered toggle */
  engineeredSensorIndices?: number[];
  sensorDocs?: SensorDoc[];
  eventDocs?: EventDoc[];
  learningQuests: {
    title: string;
    description: string;
    fileHint?: 'architecture.json' | 'reward.js' | 'agent.js';
  }[];
  createEnv: () => GameEnvironment;
  defaultBlueprint: AIBlueprintFiles;
  dqnBlueprint: AIBlueprintFiles;
}

export interface NetworkSnapshot {
  layerSizes: number[];
  activations: number[][];
  weights: number[][][];
}

export interface TrainingMetricPoint {
  step: number; // generation (GA) or episode (DQN)
  bestFitness: number;
  avgFitness: number;
  bestScore: number;
  avgScore?: number;
  loss?: number;
  epsilon?: number;
}

export interface RecordedReplay {
  id: string;
  label: string;
  generation: number;
  algorithm: AlgorithmType;
  seed: number;
  score: number;
  fitness: number;
  actions: number[];
  timestamp: number;
}

export interface SerializedModel {
  version: 1;
  gameId: GameId;
  algorithm: AlgorithmType;
  architecture: ArchitectureConfig;
  weights: {
    layerSizes: number[];
    activations: ActivationType[];
    weights: number[][];
    biases: number[][];
  };
  bestScore: number;
  generation: number;
  totalSteps?: number;
  bestFitnessEver?: number;
  lastGenBestScore?: number;
  lastGenAvgScore?: number;
  metrics?: TrainingMetricPoint[];
  afterstateMode?: boolean;
  selfPlay?: boolean;
}
