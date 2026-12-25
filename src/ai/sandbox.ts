import { ArchitectureConfig } from './types';

export type RewardFn = (
  prevState: Record<string, number | boolean>,
  state: Record<string, number | boolean>,
  action: number,
  events: Record<string, number | boolean>
) => number;

export interface AgentContext {
  algorithm: 'ga' | 'dqn';
  epsilon: number;
  numActions: number;
  step: number;
  generation: number;
}

export type PolicyFn = (
  obs: number[],
  forward: (input: number[]) => number[],
  ctx: AgentContext
) => number;

export type SensorsFn = (
  obs: number[],
  state: Record<string, number | boolean>
) => number[];

export function makeDefaultSensorsJs(gameName: string, inputLabels: string[]): string {
  const mappingLines = inputLabels
    .map((lbl, idx) => ` *   obs[${String(idx).padStart(2, ' ')}] = ${lbl}`)
    .join('\n');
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

export const DEFAULT_SENSORS_JS = makeDefaultSensorsJs('Aktuelles Spiel', [
  'Sensor 0',
  'Sensor 1',
]);

export interface CompiledBlueprint {
  architecture: ArchitectureConfig;
  rewardFn: RewardFn;
  policyFn: PolicyFn;
  error: string | null;
}

export function parseArchitecture(jsonText: string): {
  config: ArchitectureConfig | null;
  error: string | null;
} {
  try {
    const parsed = JSON.parse(jsonText) as ArchitectureConfig;
    if (!parsed || typeof parsed !== 'object') {
      return { config: null, error: 'architecture.json muss ein JSON-Objekt sein.' };
    }
    if (!Array.isArray(parsed.hiddenLayers)) {
      return { config: null, error: 'hiddenLayers muss ein Array sein.' };
    }
    for (const layer of parsed.hiddenLayers) {
      if (typeof layer.units !== 'number' || layer.units < 1 || layer.units > 128) {
        return { config: null, error: 'Jeder Hidden Layer braucht 1 bis 128 Neuronen (units).' };
      }
    }
    return { config: parsed, error: null };
  } catch (e) {
    return {
      config: null,
      error: `JSON-Fehler in architecture.json: ${(e as Error).message}`,
    };
  }
}

export function compileRewardCode(code: string): { fn: RewardFn | null; error: string | null } {
  try {
    // Wrap user code so `function computeReward(...)` is returned cleanly
    const factory = new Function(
      `"use strict";\n${code}\n; if (typeof computeReward !== 'function') throw new Error('Funktion computeReward(prevState, state, action, events) fehlt!'); return computeReward;`
    );
    const fn = factory() as RewardFn;
    // Quick smoke test with dummy data
    const testVal = fn({}, {}, 0, {});
    if (typeof testVal !== 'number' || Number.isNaN(testVal)) {
      return { fn: null, error: 'computeReward muss eine gültige Zahl (number) zurückgeben.' };
    }
    return { fn, error: null };
  } catch (e) {
    return { fn: null, error: `Fehler in reward.js: ${(e as Error).message}` };
  }
}

export function compileAgentCode(code: string): { fn: PolicyFn | null; error: string | null } {
  try {
    const factory = new Function(
      `"use strict";\n${code}\n; if (typeof selectAction !== 'function') throw new Error('Funktion selectAction(obs, forward, ctx) fehlt!'); return selectAction;`
    );
    const fn = factory() as PolicyFn;
    return { fn, error: null };
  } catch (e) {
    return { fn: null, error: `Fehler in agent.js: ${(e as Error).message}` };
  }
}

export function compileSensorsCode(code?: string): { fn: SensorsFn | null; error: string | null } {
  if (!code || !code.trim()) return { fn: null, error: null };
  // Fast zero-overhead check: if untouched default, skip runtime wrapper completely
  const stripped = code
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/\/\/.*$/gm, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (stripped === 'function transformSensors(obs, state) { return obs; }') {
    return { fn: null, error: null };
  }
  try {
    const factory = new Function(
      `"use strict";\n${code}\n; if (typeof transformSensors !== 'function') throw new Error('Funktion transformSensors(obs, state) fehlt!'); return transformSensors;`
    );
    const fn = factory() as SensorsFn;
    const sample = fn([0, 0, 0, 0], { score: 0 });
    if (!Array.isArray(sample)) {
      return { fn: null, error: 'transformSensors muss ein Zahlen-Array zurückgeben.' };
    }
    return { fn, error: null };
  } catch (e) {
    return { fn: null, error: `Fehler in sensors.js: ${(e as Error).message}` };
  }
}
