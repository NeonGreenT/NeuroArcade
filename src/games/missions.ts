import { AIBlueprintFiles, GameId } from '../ai/types';
import { GAMES_REGISTRY } from './registry';

export interface DebugMission {
  id: string;
  number: number;
  title: string;
  concept: string;
  difficulty: 'Leicht' | 'Mittel' | 'Fortgeschritten';
  gameId: GameId;
  symptom: string;
  goalText: string;
  hint: string;
  targetRightTab: 'builder' | 'sensors' | 'code';
  targetCodeTab?: 'architecture.json' | 'reward.js' | 'agent.js';
  brokenFiles: AIBlueprintFiles;
  brokenSensorMask?: boolean[];
  checkSolved: (ctx: {
    gameId: GameId;
    algorithm: 'ga' | 'dqn';
    bestScore: number;
    valAvgScore: number | null;
    maskedSensorCount: number;
  }) => boolean;
}

const SNAKE_BASE = GAMES_REGISTRY.snake.defaultBlueprint;
const PONG_BASE = GAMES_REGISTRY.pong.defaultBlueprint;
const PONG_DQN_BASE = GAMES_REGISTRY.pong.dqnBlueprint;

export const DEBUG_MISSIONS: DebugMission[] = [
  {
    id: 'reward-hacking',
    number: 1,
    title: 'Der feige Kreis-Schlängler',
    concept: 'Reward Hacking',
    difficulty: 'Leicht',
    gameId: 'snake',
    symptom:
      'Die Snake ignoriert Äpfel fast komplett und fährt lieber feige im sicheren Raum herum – obwohl sie technisch funktioniert!',
    goalText: 'Repariere reward.js und erreiche mindestens Score 8.',
    hint: 'Schau in reward.js: Überleben gibt +3 pro Schritt, aber ein Apfel nur +1 und Tod -500 (Feiglings-Falle!). Mach Äpfel viel wertvoller (+25), Überleben winzig (+0.05) und Tod moderat (-15).',
    targetRightTab: 'code',
    targetCodeTab: 'reward.js',
    brokenFiles: {
      ...SNAKE_BASE,
      rewardCode: `/**
 * MISSION 1 — KAPUTTE reward.js (Reward Hacking!)
 * Finde heraus, warum die KI lieber im Kreis fährt statt Äpfel zu fressen!
 */
function computeReward(prevState, state, action, events) {
  let reward = 3.0; // <-- Verdächtig hoch für bloßes Überleben?

  if (events.ateFood) {
    reward += 1.0;  // <-- Viel kleiner als 10 Schritte Rumfahren!
  }

  if (events.died) reward -= 500; // <-- Extreme Feiglings-Falle!
  return reward;
}
`,
    },
    checkSolved: (ctx) => ctx.gameId === 'snake' && ctx.bestScore >= 8,
  },
  {
    id: 'sensor-blindness',
    number: 2,
    title: 'Der blinde Torwart',
    concept: 'Feature Engineering & Sensoren',
    difficulty: 'Leicht',
    gameId: 'pong',
    symptom:
      'Die Pong-KI reagiert ständig zu spät und kann den Ball kaum abfangen – irgendetwas fehlt ihrer Wahrnehmung!',
    goalText: 'Entdecke & aktiviere die abgeklebten Sensoren im Tab „Sensoren & Events“ und erreiche Score 5.',
    hint: 'Öffne rechts den Tab „Sensoren & Events“. Dort sind „Ball VY“ und „Delta Y (Ball-Paddle)“ abgeklebt (durchgestrichenes Auge) – klick auf „Alle an“!',
    targetRightTab: 'sensors',
    brokenFiles: PONG_BASE,
    // Pong has 7 sensors: [BallX, BallY, BallVX, BallVY, PaddleY, DeltaY, OppY] -> mask BallVY (3) and DeltaY (5)
    brokenSensorMask: [true, true, true, false, true, false, true],
    checkSolved: (ctx) =>
      ctx.gameId === 'pong' && ctx.maskedSensorCount === 0 && ctx.bestScore >= 5,
  },
  {
    id: 'inbreeding-plateau',
    number: 3,
    title: 'Genetische Inzucht & Plateau',
    concept: 'Exploration, Mutation & Generalisierung',
    difficulty: 'Mittel',
    gameId: 'snake',
    symptom:
      'Die Evolution steckt komplett fest: winzige Population, fast null Mutation und extremer Selektionsdruck erzeugen nur noch identische Klone.',
    goalText:
      'Befreie die KI im Builder (Population / Mutation / Auto-Tune) und schaffe im „Test-Seeds“-Check mindestens Ø 5.',
    hint: 'Stell im Builder Population auf 64–120, Mutationsrate auf ~12–18%, Mutationsstärke auf ~0.30 (oder schalte Auto-Tune AN), lass kurz Multi-Core laufen und klick oben auf „Test-Seeds“!',
    targetRightTab: 'builder',
    brokenFiles: {
      ...SNAKE_BASE,
      architectureJson: JSON.stringify(
        {
          ...JSON.parse(SNAKE_BASE.architectureJson),
          name: 'Mission 3 — Eingefrorene Evolution',
          ga: {
            populationSize: 12,
            eliteCount: 8,
            mutationRate: 0.01,
            mutationStrength: 0.02,
            crossoverRate: 0.1,
            tournamentSize: 9,
            autoTune: false,
          },
        },
        null,
        2
      ),
    },
    checkSolved: (ctx) =>
      ctx.gameId === 'snake' && ctx.valAvgScore !== null && ctx.valAvgScore >= 5,
  },
  {
    id: 'dqn-explosion',
    number: 4,
    title: 'DQN-Gradienten-Explosion',
    concept: 'Deep RL Stabilität & Reward-Skala',
    difficulty: 'Fortgeschritten',
    gameId: 'pong',
    symptom:
      'Im Deep-RL-Modus (Double DQN) explodiert der Loss und die KI lernt nichts – sowohl Learning Rate als auch Reward-Skala sind völlig überdreht!',
    goalText:
      'Zähme Learning Rate (z. B. 0.002) in architecture.json & skaliere reward.js vernünftig (-20..+30), bis Score ≥ 4 fällt.',
    hint: 'Senke in architecture.json (oder im Builder) learningRate von 0.08 auf ~0.002 und ändere in reward.js die extremen Werte (+500 / -1000) auf normale Werte (+12 / -18).',
    targetRightTab: 'code',
    targetCodeTab: 'reward.js',
    brokenFiles: {
      ...PONG_DQN_BASE,
      architectureJson: JSON.stringify(
        {
          ...JSON.parse(PONG_DQN_BASE.architectureJson),
          name: 'Mission 4 — Explodierendes DQN',
          dqn: {
            ...JSON.parse(PONG_DQN_BASE.architectureJson).dqn,
            learningRate: 0.08,
          },
        },
        null,
        2
      ),
      rewardCode: `/**
 * MISSION 4 — KAPUTTE DQN-Skalierung!
 * Extreme Rewards + zu hohe Learning Rate sprengen Backpropagation.
 */
function computeReward(prevState, state, action, events) {
  let reward = 0;
  if (events.hitPaddle) reward += 500;
  if (events.scored) reward += 1000;
  if (events.missed) reward -= 1000;
  return reward;
}
`,
    },
    checkSolved: (ctx) =>
      ctx.gameId === 'pong' && ctx.algorithm === 'dqn' && ctx.bestScore >= 4,
  },
];
