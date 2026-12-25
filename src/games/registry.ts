import { AIBlueprintFiles, ArchitectureConfig, GameId, GameMeta } from '../ai/types';
import { BILLIARD_ACTION_LABELS, BILLIARD_INPUT_LABELS, BilliardEnv } from './billiard';
import { PACMAN_ACTION_LABELS, PACMAN_INPUT_LABELS, PacmanEnv } from './pacman';
import { PINBALL_ACTION_LABELS, PINBALL_INPUT_LABELS, PinballEnv } from './pinball';
import { PONG_ACTION_LABELS, PONG_INPUT_LABELS, PongEnv } from './pong';
import { SNAKE_ACTION_LABELS, SNAKE_INPUT_LABELS, SnakeEnv } from './snake';
import { TETRIS_ACTION_LABELS, TETRIS_INPUT_LABELS, TetrisEnv } from './tetris';

function makeArch(
  name: string,
  algorithm: 'ga' | 'dqn',
  hidden: [number, 'relu' | 'tanh' | 'leakyRelu'][],
  popSize = 25,
  mutRate = 0.14,
  mutStrength = 0.35,
  gaOverrides?: Partial<ArchitectureConfig['ga']>,
  outputActOverride?: ArchitectureConfig['outputActivation']
): string {
  const cfg: ArchitectureConfig = {
    name,
    algorithm,
    hiddenLayers: hidden.map(([units, activation]) => ({ units, activation })),
    outputActivation: outputActOverride ?? (algorithm === 'dqn' ? 'linear' : 'tanh'),
    ga: {
      populationSize: popSize,
      eliteCount: Math.max(2, Math.floor(popSize * 0.16)),
      mutationRate: mutRate,
      mutationStrength: mutStrength,
      crossoverRate: 0.7,
      ...gaOverrides,
    },
    dqn: {
      learningRate: 0.0025,
      gamma: 0.95,
      epsilonStart: 0.9,
      epsilonMin: 0.05,
      epsilonDecay: 0.985,
      batchSize: 32,
      replayBufferSize: 8000,
      targetUpdateSteps: 120,
      trainEverySteps: 4,
    },
  };
  return JSON.stringify(cfg, null, 2);
}

const DEFAULT_AGENT_JS = `/**
 * agent.js — Entscheidungslogik (Policy) deiner KI
 *
 * Parameter:
 * - obs:     Zahlen-Array der Sensoren (Eingänge des Netzes)
 * - forward: Funktion forward(obs) -> Array mit Output-Werten pro Aktion
 * - ctx:     { algorithm, epsilon, numActions, step, generation }
 *
 * Rückgabe: Index der gewählten Aktion (0 .. numActions - 1)
 */
function selectAction(obs, forward, ctx) {
  // Im DQN-Modus: Epsilon-Greedy Exploration (Zufall zum Entdecken neuer Strategien)
  if (ctx.algorithm === 'dqn' && Math.random() < ctx.epsilon) {
    return Math.floor(Math.random() * ctx.numActions);
  }

  // Vorwärtsdurchlauf durch dein Neuronales Netz
  const outputs = forward(obs);

  // Argmax: Aktion mit höchstem Output-Wert wählen
  let bestAction = 0;
  let bestValue = -Infinity;
  for (let i = 0; i < outputs.length; i++) {
    if (outputs[i] > bestValue) {
      bestValue = outputs[i];
      bestAction = i;
    }
  }
  return bestAction;
}
`;

function makeBlueprints(
  name: string,
  gaHidden: [number, 'relu' | 'tanh' | 'leakyRelu'][],
  dqnHidden: [number, 'relu' | 'tanh' | 'leakyRelu'][],
  rewardCode: string,
  popSize = 25
): { defaultBlueprint: AIBlueprintFiles; dqnBlueprint: AIBlueprintFiles } {
  return {
    defaultBlueprint: {
      architectureJson: makeArch(`${name} — Neuroevolution`, 'ga', gaHidden, popSize),
      rewardCode,
      agentCode: DEFAULT_AGENT_JS,
    },
    dqnBlueprint: {
      architectureJson: makeArch(`${name} — Deep Q-Network`, 'dqn', dqnHidden, popSize),
      rewardCode,
      agentCode: DEFAULT_AGENT_JS,
    },
  };
}

const SNAKE_REWARD = `/**
 * reward.js — Belohnungsfunktion (Fitness / Reward Shaping)
 * Optimiertes "Anti-Circling Endgame"-Preset (kein Schleifen-Farmen, sauberer Board-Clear!)
 */
function computeReward(prevState, state, action, events) {
  let reward = -0.02; // Leichter Zeitdruck: verhindert sinnloses Im-Kreis-Drehen!

  if (events.ateFood) {
    // Progressiver Apfel-Bonus: späte Äpfel bei voller Schlange zählen stärker!
    reward += 25 + (state.score || 0) * 0.45;
  } else if (events.closerToFood) {
    reward += 0.16;  // Klare Führung Richtung Apfel
  } else {
    reward -= 0.18;  // Strafe beim Wegbewegen
  }

  // Platzsparendes Falten NUR belohnen, wenn es gleichzeitig Richtung Apfel geht (kein Kreis-Farmen!)
  if (events.wallHugging && events.closerToFood && (state.score || 0) > 20) {
    reward += 0.04;
  }

  // Perfekter Board-Clear (253/253 Äpfel): Abschluss-Bonus + Speedrun-Tie-Breaker!
  if (events.won) {
    reward += Math.max(200, 500 - (state.steps || 0) * 0.05);
  }

  if (events.died) reward -= 14;     // Wand oder eigenen Körper getroffen
  if (events.starved) reward -= 20;  // Zu lange im Kreis gelaufen

  return reward;
}
`;

const PONG_REWARD = `/**
 * reward.js — Belohnungsfunktion für Pong
 */
function computeReward(prevState, state, action, events) {
  let reward = 0.02;

  // Ball sauber abgewehrt!
  if (events.hitPaddle) reward += 12;

  // Punkt gegen den Gegner erzielt!
  if (events.scored) reward += 30;

  // Ball auf der richtigen Höhe verfolgen, wenn er auf uns zukommt
  if (state.ballComing) {
    reward += (0.25 - Math.min(0.25, state.deltaY)) * 0.6;
  }

  if (events.missed) reward -= 18;
  return reward;
}
`;

const TETRIS_REWARD = `/**
 * reward.js — Belohnungsfunktion für Tetris
 * Tipp: Bestrafe Löcher (holes) und hohe Stapel (aggHeight) für sauberes Bauen!
 */
function computeReward(prevState, state, action, events) {
  let reward = 0.02;

  if (events.linesCleared > 0) {
    reward += events.linesCleared * events.linesCleared * 40;
  }

  if (events.placed) {
    reward += 2.0;
    const newHoles = (state.holes || 0) - (prevState.holes || 0);
    const heightDelta = (state.aggHeight || 0) - (prevState.aggHeight || 0);
    reward -= Math.max(0, newHoles) * 2.5;
    reward -= Math.max(0, heightDelta) * 0.35;
  }

  if (events.died) reward -= 20;
  return reward;
}
`;

const PACMAN_REWARD = `/**
 * reward.js — Belohnungsfunktion für Pac-Man
 */
function computeReward(prevState, state, action, events) {
  let reward = -0.02; // Ermutigt zügiges Sammeln statt Stehenbleiben

  if (events.atePellet) reward += 10;
  if (events.atePower) reward += 25;
  if (events.ateGhost) reward += 50;
  if (events.won) reward += 150;

  if (events.hitWall) reward -= 0.6; // Nicht sinnlos gegen Wände laufen
  if (events.died) reward -= 35;

  return reward;
}
`;

const PINBALL_REWARD = `/**
 * reward.js — Belohnungsfunktion für Pinball
 */
function computeReward(prevState, state, action, events) {
  let reward = 0.05; // Ball im Spiel halten

  if (events.flipperSave) reward += 35;  // Aktiver Flipper-Save = echtes Können!
  if (events.bumperHit) reward += 20;    // Bumper-Treffer!

  // Klare Strafe für Dauer-Spamen, wenn der Ball weit oben ist
  if (state.ballY < 0.62 && action !== 0) {
    reward -= 0.08;
  }

  if (events.drained) reward -= 25;
  return reward;
}
`;

const BILLIARD_REWARD = `/**
 * reward.js — Belohnungsfunktion für Billard
 */
function computeReward(prevState, state, action, events) {
  let reward = -0.02;

  // Zielen verbessern belohnen
  if (typeof prevState.aimError === 'number' && typeof state.aimError === 'number') {
    if (state.aimError < prevState.aimError) reward += 0.25;
  }

  if (events.hitTarget) reward += 12;      // Zielkugel getroffen!
  if (events.pottedBall) reward += 60;     // Kugel versenkt!
  if (events.clearedTable) reward += 150;  // Tisch abgeräumt!
  if (events.scratch) reward -= 25;        // Weiße versenkt (Foul)

  return reward;
}
`;

export const GAMES_REGISTRY: Record<GameId, GameMeta> = {
  snake: {
    id: 'snake',
    name: 'Snake',
    tagline: 'Gefahrensensoren & Wegfindung — lernt sichtbar in < 30 Sekunden',
    difficulty: 'Einsteiger',
    accent: '#10b981',
    inputLabels: SNAKE_INPUT_LABELS,
    actionLabels: SNAKE_ACTION_LABELS,
    controlsHint: 'Pfeiltasten / WASD',
    engineeredSensorIndices: [10, 11, 12, 13, 14, 15],
    createEnv: () => new SnakeEnv(),
    defaultBlueprint: {
      architectureJson: makeArch(
        'Snake — 200+ Endgame-Tuned GA',
        'ga',
        [[10, 'tanh']],
        120,
        0.15,
        0.3,
        { eliteCount: 12, crossoverRate: 0.3, tournamentSize: 5, autoTune: true },
        'linear'
      ),
      rewardCode: SNAKE_REWARD,
      agentCode: DEFAULT_AGENT_JS,
    },
    dqnBlueprint: {
      architectureJson: makeArch('Snake — Deep Q-Network', 'dqn', [[24, 'relu'], [16, 'relu']], 25),
      rewardCode: SNAKE_REWARD,
      agentCode: DEFAULT_AGENT_JS,
    },
    learningQuests: [
      {
        title: '1. Evolution live beobachten',
        description: 'Starte das Training im Parallel-Grid (25 Agents) und erhöhe Speed auf 10×. Schon nach 5–10 Generationen meiden sie Wände und jagen Äpfel.',
      },
      {
        title: '2. Reward Shaping testen',
        description: 'Öffne reward.js und ändere `closerToFood` von `0.35` auf `0`. Beobachte, wie viel schwerer die KI den ersten Apfel findet!',
        fileHint: 'reward.js',
      },
      {
        title: '3. Generationen im Replay-Race vergleichen',
        description: 'Wechsle oben auf „Replay-Race“, wähle Gen 1 und deine beste Generation aus und lass sie parallel gegeneinander laufen.',
      },
    ],
  },
  pong: {
    id: 'pong',
    name: 'Pong',
    tagline: 'Ball-Tracking & Reflexe — ideal für GA und Deep Q-Learning (DQN)',
    difficulty: 'Einsteiger',
    accent: '#22d3ee',
    inputLabels: PONG_INPUT_LABELS,
    actionLabels: PONG_ACTION_LABELS,
    controlsHint: 'W / S oder Pfeil Hoch / Runter',
    supportsSelfPlay: true,
    engineeredSensorIndices: [7],
    createEnv: () => new PongEnv(),
    ...makeBlueprints('Pong', [[12, 'tanh'], [8, 'tanh']], [[24, 'relu'], [16, 'relu']], PONG_REWARD, 25),
    learningQuests: [
      {
        title: '1. GA vs. DQN vergleichen',
        description: 'Trainiere Pong 30 Sekunden mit Neuroevolution (GA), schalte danach oben auf „Deep RL (DQN)“ um und beobachte den Loss & Epsilon-Abfall.',
        fileHint: 'architecture.json',
      },
      {
        title: '2. Kleineres Netz testen',
        description: 'Reduziere im visuellen Builder die Hidden Layer auf nur 1 Layer mit 6 Neuronen. Reicht das schon für perfektes Ball-Tracking?',
        fileHint: 'architecture.json',
      },
    ],
  },
  tetris: {
    id: 'tetris',
    name: 'Tetris',
    tagline: 'Kombinatorik, Lücken vermeiden & Reihen abräumen',
    difficulty: 'Mittel',
    accent: '#c084fc',
    inputLabels: TETRIS_INPUT_LABELS,
    actionLabels: TETRIS_ACTION_LABELS,
    controlsHint: 'A/D Bewegen, W Drehen, Leertaste Drop',
    supportsAfterstate: true,
    createEnv: () => new TetrisEnv(),
    ...makeBlueprints('Tetris', [[20, 'relu'], [12, 'tanh']], [[32, 'relu'], [24, 'relu']], TETRIS_REWARD, 25),
    learningQuests: [
      {
        title: '1. Löcher-Strafe feintunen',
        description: 'Erhöhe in reward.js die Strafe für `newHoles` (z. B. von `2.5` auf `5.0`), damit die KI flacher und sauberer stapelt.',
        fileHint: 'reward.js',
      },
      {
        title: '2. Live-Aktivierungen studieren',
        description: 'Schau im Single-Modus auf den Neuronen-Graph: Welche Eingänge (Löcher, Unebenheit) feuern kurz vor einem Hard-Drop?',
      },
    ],
  },
  pacman: {
    id: 'pacman',
    name: 'Pac-Man',
    tagline: 'Labyrinth-Navigation, Geister ausweichen & Power-Pellets nutzen',
    difficulty: 'Mittel',
    accent: '#facc15',
    inputLabels: PACMAN_INPUT_LABELS,
    actionLabels: PACMAN_ACTION_LABELS,
    controlsHint: 'Pfeiltasten / WASD',
    engineeredSensorIndices: [4, 5, 6, 7],
    createEnv: () => new PacmanEnv(),
    ...makeBlueprints('Pac-Man', [[20, 'relu'], [12, 'tanh']], [[32, 'relu'], [24, 'relu']], PACMAN_REWARD, 25),
    learningQuests: [
      {
        title: '1. Wand-Kollisionen abgewöhnen',
        description: 'Beobachte in Gen 1, wie Agents oft an Wänden hängen bleiben – und wie `hitWall` in reward.js sie zwingt, echte Gänge zu nehmen.',
        fileHint: 'reward.js',
      },
      {
        title: '2. Power-Pellet-Gier steuern',
        description: 'Verändere den Bonus für `ateGhost` und `atePower`, um aus einer vorsichtigen KI einen aggressiven Geisterjäger zu machen!',
        fileHint: 'reward.js',
      },
    ],
  },
  pinball: {
    id: 'pinball',
    name: 'Pinball',
    tagline: 'Echte 2D-Physik mit Flippern, Bumpern & Timing-Kontrolle',
    difficulty: 'Fortgeschritten',
    accent: '#fb7185',
    inputLabels: PINBALL_INPUT_LABELS,
    actionLabels: PINBALL_ACTION_LABELS,
    controlsHint: 'A / Pfeil Links = Linker Flipper, D / Pfeil Rechts = Rechter Flipper',
    createEnv: () => new PinballEnv(),
    defaultBlueprint: {
      architectureJson: makeArch(
        'Pinball — Timing-Tuned GA',
        'ga',
        [[12, 'tanh']],
        64,
        0.14,
        0.30,
        { eliteCount: 8, crossoverRate: 0.4, tournamentSize: 4, autoTune: true },
        'linear'
      ),
      rewardCode: PINBALL_REWARD,
      agentCode: DEFAULT_AGENT_JS,
    },
    dqnBlueprint: {
      architectureJson: makeArch('Pinball — Deep Q-Network', 'dqn', [[24, 'relu'], [16, 'relu']], 25),
      rewardCode: PINBALL_REWARD,
      agentCode: DEFAULT_AGENT_JS,
    },
    learningQuests: [
      {
        title: '1. Anti-Spam-Timing entdecken',
        description: 'Ohne Strafe halten KIs beide Flipper einfach dauerhaft oben. Sieh dir in reward.js die Zeile `ballY < 0.65` an, die echtes Timing erzwingt!',
        fileHint: 'reward.js',
      },
      {
        title: '2. Parallel-Arena mit 36 Flippertischen',
        description: 'Stell `populationSize` in architecture.json auf `36` und genieße die neonleuchtende Pinball-Wand im Parallel-Modus.',
        fileHint: 'architecture.json',
      },
    ],
  },
  billiard: {
    id: 'billiard',
    name: 'Billard',
    tagline: '2D-Stoßphysik, Zielwinkel berechnen & Kugeln versenken',
    difficulty: 'Fortgeschritten',
    accent: '#34d399',
    inputLabels: BILLIARD_INPUT_LABELS,
    actionLabels: BILLIARD_ACTION_LABELS,
    controlsHint: 'A/D Zielen, W Sanfter Stoß, Leertaste Starker Stoß',
    createEnv: () => new BilliardEnv(),
    ...makeBlueprints('Billard', [[18, 'tanh'], [12, 'tanh']], [[24, 'relu'], [16, 'relu']], BILLIARD_REWARD, 25),
    learningQuests: [
      {
        title: '1. Zielwinkel-Sensoren verstehen',
        description: 'Der Input `Zielwinkel Delta` gibt die Winkeldifferenz zur nächsten Kugel an. Schon nach wenigen Generationen zielt die KI sauber darauf!',
      },
      {
        title: '2. Eigene Stoß-Policy schreiben',
        description: 'Experimentiere in agent.js damit, erst zu schießen, wenn die KI sicher ausgerichtet ist – echtes Hybrid-AI-Engineering!',
        fileHint: 'agent.js',
      },
    ],
  },
};

export const GAME_LIST: GameMeta[] = Object.values(GAMES_REGISTRY);
