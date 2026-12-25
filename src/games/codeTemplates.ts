import { AIBlueprintFiles, GameId } from '../ai/types';
import { Lang } from '../i18n';

export const AGENT_CODE_BY_LANG: Record<Lang, string> = {
  de: `/**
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
`,
  en: `/**
 * agent.js — Decision Policy of Your AI
 *
 * Parameters:
 * - obs:     Numeric array of sensor values (network inputs)
 * - forward: Function forward(obs) -> array of output scores per action
 * - ctx:     { algorithm, epsilon, numActions, step, generation }
 *
 * Return: Index of the chosen action (0 .. numActions - 1)
 */
function selectAction(obs, forward, ctx) {
  // In DQN mode: epsilon-greedy exploration (random moves to discover new strategies)
  if (ctx.algorithm === 'dqn' && Math.random() < ctx.epsilon) {
    return Math.floor(Math.random() * ctx.numActions);
  }

  // Forward pass through your neural network
  const outputs = forward(obs);

  // Argmax: pick the action with the highest output value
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
`,
};

export const REWARD_CODE_EN: Record<GameId, string> = {
  snake: `/**
 * reward.js — Reward Function (Fitness / Reward Shaping)
 * Tuned "Anti-Circling Endgame" preset (prevents loop farming, clean board clear!)
 */
function computeReward(prevState, state, action, events) {
  let reward = -0.02; // Gentle time pressure: prevents pointless circling!

  if (events.ateFood) {
    // Progressive apple bonus: late apples on a full board are worth more!
    reward += 25 + (state.score || 0) * 0.45;
  } else if (events.closerToFood) {
    reward += 0.16;  // Clear guidance toward the apple
  } else {
    reward -= 0.18;  // Penalty when moving away
  }

  // Only reward tight wall-folding when ALSO moving closer to food (no loop farming!)
  if (events.wallHugging && events.closerToFood && (state.score || 0) > 20) {
    reward += 0.04;
  }

  // Perfect board clear (253/253 apples): completion bonus + speedrun tie-breaker!
  if (events.won) {
    reward += Math.max(200, 500 - (state.steps || 0) * 0.05);
  }

  if (events.died) reward -= 14;     // Hit wall or own tail
  if (events.starved) reward -= 20;  // Wandered in circles too long

  return reward;
}
`,
  pong: `/**
 * reward.js — Reward Function for Pong
 */
function computeReward(prevState, state, action, events) {
  let reward = 0.02;

  // Cleanly deflected the ball!
  if (events.hitPaddle) reward += 12;

  // Scored a point against the opponent!
  if (events.scored) reward += 30;

  // Track the incoming ball at the right height
  if (state.ballComing) {
    reward += (0.25 - Math.min(0.25, state.deltaY)) * 0.6;
  }

  if (events.missed) reward -= 18;
  return reward;
}
`,
  tetris: `/**
 * reward.js — Reward Function for Tetris
 * Tip: Penalize holes and tall stacks (aggHeight) for clean stacking!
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
`,
  pacman: `/**
 * reward.js — Reward Function for Pac-Man
 */
function computeReward(prevState, state, action, events) {
  let reward = -0.02; // Encourages active pellet collection instead of standing still

  if (events.atePellet) reward += 10;
  if (events.atePower) reward += 25;
  if (events.ateGhost) reward += 50;
  if (events.won) reward += 150;

  if (events.hitWall) reward -= 0.6; // Avoid bumping into walls
  if (events.died) reward -= 35;

  return reward;
}
`,
  pinball: `/**
 * reward.js — Reward Function for Pinball
 */
function computeReward(prevState, state, action, events) {
  let reward = 0.05; // Keep the ball alive

  if (events.flipperSave) reward += 35;  // Active flipper save = real skill!
  if (events.bumperHit) reward += 20;    // Bumper hit!

  // Clear penalty for spamming flippers while the ball is high up
  if (state.ballY < 0.62 && action !== 0) {
    reward -= 0.08;
  }

  if (events.drained) reward -= 25;
  return reward;
}
`,
  billiard: `/**
 * reward.js — Reward Function for Billiard
 */
function computeReward(prevState, state, action, events) {
  let reward = -0.02;

  // Reward improving aim alignment
  if (typeof prevState.aimError === 'number' && typeof state.aimError === 'number') {
    if (state.aimError < prevState.aimError) reward += 0.25;
  }

  if (events.hitTarget) reward += 12;      // Hit target ball!
  if (events.pottedBall) reward += 60;     // Potted a ball!
  if (events.clearedTable) reward += 150;  // Cleared the entire table!
  if (events.scratch) reward -= 25;        // Potted the cue ball (foul)

  return reward;
}
`,
};

export function makeLocalizedSensorsJs(
  gameName: string,
  inputLabels: string[],
  lang: Lang
): string {
  const mappingLines = inputLabels
    .map((lbl, idx) => ` *   obs[${String(idx).padStart(2, ' ')}] = ${lbl}`)
    .join('\n');
  if (lang === 'en') {
    return `/**
 * sensors.js — All Default Sensors for ${gameName} & Custom Transforms (Pro)
 *
 * Input vector (obs) for this game (${inputLabels.length} sensors):
${mappingLines}
 *
 * You can amplify, dampen, mask out (set to 0), or combine sensors here!
 * As long as it returns "obs" unchanged, it runs with 0% runtime overhead.
 */
function transformSensors(obs, state) {
  return obs;
}
`;
  }
  return `/**
 * sensors.js — Alle Default-Sensoren für ${gameName} & eigene Transformationen (Pro)
 *
 * Eingangs-Vektor (obs) dieses Spiels (${inputLabels.length} Sensoren):
${mappingLines}
 *
 * Du kannst hier jeden einzelnen Sensor verstärken, dämpfen, abkleben (auf 0 setzen)
 * oder nicht-linear skalieren (z. B. Math.pow(obs[i], 2) oder Kombinationen bilden)!
 * Solange unverändert "return obs;" zurückgegeben wird, läuft alles mit 0 % Overhead.
 */
function transformSensors(obs, state) {
  return obs;
}
`;
}

/**
 * Swaps untouched default code templates (reward.js, agent.js, sensors.js) between DE and EN.
 * User-edited custom code is NEVER overwritten!
 */
export function localizeBlueprintFiles(
  files: AIBlueprintFiles,
  defaultDeReward: string,
  gameId: GameId,
  gameName: string,
  inputLabels: string[],
  targetLang: Lang
): AIBlueprintFiles {
  const norm = (s: string) => s.trim().replace(/\r\n/g, '\n');
  const next: AIBlueprintFiles = { ...files };

  // 1. reward.js
  const isDefaultDeReward = norm(files.rewardCode) === norm(defaultDeReward);
  const isDefaultEnReward = norm(files.rewardCode) === norm(REWARD_CODE_EN[gameId]);
  if (isDefaultDeReward || isDefaultEnReward) {
    next.rewardCode = targetLang === 'en' ? REWARD_CODE_EN[gameId] : defaultDeReward;
  }

  // 2. agent.js
  const isDefaultDeAgent = norm(files.agentCode) === norm(AGENT_CODE_BY_LANG.de);
  const isDefaultEnAgent = norm(files.agentCode) === norm(AGENT_CODE_BY_LANG.en);
  if (isDefaultDeAgent || isDefaultEnAgent) {
    next.agentCode = AGENT_CODE_BY_LANG[targetLang];
  }

  // 3. sensors.js (if explicitly stored and untouched)
  if (files.sensorsCode) {
    const defDe = makeLocalizedSensorsJs(gameName, inputLabels, 'de');
    const defEn = makeLocalizedSensorsJs(gameName, inputLabels, 'en');
    if (norm(files.sensorsCode) === norm(defDe) || norm(files.sensorsCode) === norm(defEn)) {
      next.sensorsCode = makeLocalizedSensorsJs(gameName, inputLabels, targetLang);
    }
  }

  return next;
}
