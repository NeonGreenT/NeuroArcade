import React from 'react';
import { Plus, Trash2, Sparkles, Sliders, Wand2 } from 'lucide-react';
import { ActivationType, ArchitectureConfig } from '../ai/types';
import { Lang, TRANSLATIONS } from '../i18n';
import { InfoTip } from './InfoTip';

interface VisualArchBuilderProps {
  config: ArchitectureConfig | null;
  inputCount: number;
  outputCount: number;
  paramCount: number;
  autoTuneStatus?: string;
  effectiveMutRate?: number;
  effectiveMutStr?: number;
  beginnerMode?: boolean;
  lang?: Lang;
  onChangeConfig: (next: ArchitectureConfig) => void;
  onLiveGrow?: () => void;
  onLivePrune?: () => void;
}

const ACTIVATIONS: ActivationType[] = ['relu', 'tanh', 'leakyRelu', 'sigmoid', 'linear'];

export const VisualArchBuilder: React.FC<VisualArchBuilderProps> = ({
  config,
  inputCount,
  outputCount,
  paramCount,
  autoTuneStatus,
  effectiveMutRate,
  effectiveMutStr,
  beginnerMode = false,
  lang = 'de',
  onChangeConfig,
  onLiveGrow,
  onLivePrune,
}) => {
  const t = TRANSLATIONS[lang];
  if (!config) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/20 p-3 text-xs text-rose-300">
        architecture.json enthält aktuell ungültiges JSON – bitte im Code-Tab korrigieren.
      </div>
    );
  }

  const updateLayer = (
    idx: number,
    patch: Partial<{ units: number; activation: ActivationType }>
  ) => {
    const hiddenLayers = config.hiddenLayers.map((l, i) => (i === idx ? { ...l, ...patch } : l));
    onChangeConfig({ ...config, hiddenLayers });
  };

  const addLayer = () => {
    if (config.hiddenLayers.length >= 4) return;
    onChangeConfig({
      ...config,
      hiddenLayers: [...config.hiddenLayers, { units: 12, activation: 'relu' }],
    });
  };

  const removeLayer = (idx: number) => {
    onChangeConfig({
      ...config,
      hiddenLayers: config.hiddenLayers.filter((_, i) => i !== idx),
    });
  };

  return (
    <div className="space-y-3">
      {/* Architecture Layers */}
      <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] p-3">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-cyan-400">
            <Sparkles className="h-3.5 w-3.5" />
            {t.builderTitle}
            <InfoTip
              title="Netzwerk-Architektur"
              body="Bestimmt, wie viele Rechenschichten (Hidden Layers) zwischen Sensoren und Aktionen liegen. Mehr Neuronen = komplexere Strategien möglich, aber langsameres Lernen."
              tip="Für Minigames ist 1 Hidden Layer (12–16 Neuronen) oft schneller als 3 tiefe Layer!"
            />
          </div>
          <div className="flex items-center gap-1.5">
            {config.algorithm === 'ga' && !beginnerMode && (
              <button
                onClick={() =>
                  onChangeConfig({
                    ...config,
                    ga: { ...config.ga, autoTopology: !config.ga.autoTopology },
                  })
                }
                className={`flex items-center gap-1 rounded-lg px-2 py-0.5 font-mono text-[10.5px] font-semibold transition ${
                  config.ga.autoTopology
                    ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                    : 'border border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200'
                }`}
              >
                Auto-Topology: {config.ga.autoTopology ? 'AN' : 'AUS'}
                <InfoTip
                  align="right"
                  title="Bidirektionales Auto-Topology (Net2Wider + Safe Pruning)"
                  body="Sucht automatisch die kleinste optimale Netzgröße: Testet erst sicheres −2 Pruning (nur bei ≥96 % Fitness übernommen) oder wächst bei Plateaus verlustfrei um +2 Neuronen!"
                />
              </button>
            )}
            <span className="rounded bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-300">
              {paramCount.toLocaleString('de-DE')} Parameter
            </span>
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-1.5 text-xs">
            <span className="flex items-center gap-1.5 font-mono text-slate-400">
              INPUT (Sensoren)
              <InfoTip
                title="Input-Layer"
                body="Die Anzahl der Spiel-Sensoren ist fest durch das Spiel vorgegeben. Im Tab 'Sensoren & Events' siehst du genau, was jeder Eingang bedeutet."
              />
            </span>
            <span className="font-mono font-semibold text-cyan-300">{inputCount} Neuronen</span>
          </div>

          {config.hiddenLayers.map((layer, idx) => (
            <div
              key={idx}
              className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-cyan-500/25 bg-slate-900/90 px-3 py-2 text-xs"
            >
              <span className="font-mono text-slate-300">HIDDEN {idx + 1}</span>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  min={4}
                  max={64}
                  step={2}
                  value={layer.units}
                  onChange={(e) => updateLayer(idx, { units: Number(e.target.value) })}
                  className="w-20 accent-cyan-400"
                />
                <span className="w-7 text-right font-mono text-cyan-300">{layer.units}</span>
                <select
                  value={layer.activation}
                  onChange={(e) =>
                    updateLayer(idx, { activation: e.target.value as ActivationType })
                  }
                  className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[11px] text-slate-200"
                >
                  {ACTIVATIONS.map((a) => (
                    <option key={a} value={a}>
                      {a}
                    </option>
                  ))}
                </select>
                <button
                  onClick={() => removeLayer(idx)}
                  title="Layer entfernen"
                  className="rounded p-1 text-slate-500 hover:bg-rose-500/20 hover:text-rose-400"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          ))}

          <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-1.5 text-xs">
            <span className="flex items-center gap-1.5 font-mono text-slate-400">
              OUTPUT (Aktionen)
              <InfoTip
                title="Output-Aktivierung"
                body="Im GA-Modus funktioniert tanh/linear super. Im DQN-Modus sollte hier immer 'linear' stehen, weil Q-Werte beliebig hoch oder negativ werden können."
              />
            </span>
            <div className="flex items-center gap-2">
              <span className="font-mono font-semibold text-emerald-300">
                {outputCount} Neuronen
              </span>
              <select
                value={config.outputActivation}
                onChange={(e) =>
                  onChangeConfig({ ...config, outputActivation: e.target.value as ActivationType })
                }
                className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[11px] text-slate-200"
              >
                {ACTIVATIONS.map((a) => (
                  <option key={a} value={a}>
                    {a}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <button
            onClick={addLayer}
            disabled={config.hiddenLayers.length >= 4}
            className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-dashed border-cyan-500/40 py-1.5 text-xs font-medium text-cyan-300 transition hover:bg-cyan-500/10 disabled:opacity-40"
          >
            <Plus className="h-3.5 w-3.5" /> {t.addHiddenLayer}
          </button>

          {!beginnerMode && config.hiddenLayers.length > 0 && (onLiveGrow || onLivePrune) && (
            <div className="grid grid-cols-2 gap-1.5 pt-1">
              {onLiveGrow && (
                <button
                  onClick={onLiveGrow}
                  disabled={config.hiddenLayers[0].units >= 48}
                  title="Net2Wider: Fügt +2 Hidden-Neuronen hinzu, OHNE deine trainierten Gewichte zu verlieren!"
                  className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2 py-1.5 font-mono text-[10.5px] font-semibold text-emerald-300 transition hover:bg-emerald-500/20 disabled:opacity-40"
                >
                  {t.growNeurons}
                </button>
              )}
              {onLivePrune && (
                <button
                  onClick={onLivePrune}
                  disabled={config.hiddenLayers[0].units <= 4}
                  title="Magnitude Pruning: Entfernt die 2 schwächsten Hidden-Neuronen live gegen Overfitting!"
                  className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2 py-1.5 font-mono text-[10.5px] font-semibold text-amber-300 transition hover:bg-amber-500/20 disabled:opacity-40"
                >
                  {t.pruneNeurons}
                </button>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Algorithm Hyperparameters */}
      <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] p-3">
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-violet-400">
            <Sliders className="h-3.5 w-3.5" />
            {config.algorithm === 'ga' ? t.gaParamsTitle : t.dqnParamsTitle}
          </div>

          {config.algorithm === 'ga' && (
            <button
              onClick={() =>
                onChangeConfig({
                  ...config,
                  ga: { ...config.ga, autoTune: !config.ga.autoTune },
                })
              }
              className={`flex items-center gap-1 rounded-lg px-2 py-1 font-mono text-[10.5px] font-semibold transition ${
                config.ga.autoTune
                  ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                  : 'border border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200'
              }`}
            >
              <Wand2 className="h-3 w-3" />
              Auto-Tune: {config.ga.autoTune ? 'AN' : 'AUS'}
              <InfoTip
                align="right"
                title="Selbst-drosselndes Auto-Tune"
                body="Erkennt Konvergenz automatisch (drosselt Mutation & 0 Immigranten am Optimum), bremst bei Ø-Einbrüchen sofort ab und feuert auf echten Plateaus nur kurze 3-Gen-Impulse!"
              />
            </button>
          )}
        </div>

        {config.algorithm === 'ga' && config.ga.autoTune && (
          <div className="mb-2.5 flex items-center justify-between rounded-lg border border-emerald-500/25 bg-emerald-950/20 px-2.5 py-1.5 font-mono text-[11px] text-emerald-300">
            <span>Status: {autoTuneStatus || 'Aktiv'}</span>
            <span>
              Effektiv: {((effectiveMutRate ?? config.ga.mutationRate) * 100).toFixed(0)}% /{' '}
              {(effectiveMutStr ?? config.ga.mutationStrength).toFixed(2)}
            </span>
          </div>
        )}

        {config.algorithm === 'ga' ? (
          <div className="space-y-3 text-xs">
            {/* Multi-Seed Fair Exam per Agent (eliminates single-seed luck!) */}
            {!beginnerMode && (
              <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1.5">
                <span className="flex items-center gap-1 text-slate-400">
                  Eval-Seeds / Agent
                  <InfoTip
                    align="left"
                    title="Multi-Seed-Evaluation (Fairness & Konvergenz)"
                    body="1× = schnell (jeder Agent spielt 1 Seed). 3× oder 5× = jeder Agent spielt dieselben 3 bzw. 5 Seeds und wird nach Durchschnitt gerankt! Eliminiert Seed-Glück und zwingt die KI, auch fiese Seeds zu meistern."
                    tip="Im Multi-Core-Modus mit 3× konvergieren Best- & Ø-Score massiv stabiler!"
                  />
                </span>
                <div className="flex items-center gap-1">
                  {[1, 3, 5].map((s) => {
                    const active = (config.ga.evalSeeds ?? 1) === s;
                    return (
                      <button
                        key={s}
                        onClick={() =>
                          onChangeConfig({
                            ...config,
                            ga: { ...config.ga, evalSeeds: s },
                          })
                        }
                        className={`rounded px-2 py-0.5 font-mono text-[10.5px] font-semibold transition ${
                          active
                            ? 'bg-emerald-500/25 text-emerald-300 ring-1 ring-emerald-500/40'
                            : 'bg-slate-900 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {s}×
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Population up to 250 with quick presets */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span className="flex items-center gap-1">
                  {beginnerMode ? 'Gehirne gleichzeitig (Pop)' : 'Population (Agents)'}
                  <InfoTip
                    align="left"
                    title="Populationsgröße (bis 250)"
                    body="Anzahl paralleler Gehirne pro Generation. Größere Population = mehr genetische Vielfalt und höhere Chance auf Durchbrüche. Ab >36 zeigt die Arena die Top-36 live."
                    tip="Mit 100–250 Agents + Multi-Core (8T) lernt Snake/Pong massiv schneller!"
                  />
                </span>
                <div className="flex items-center gap-1">
                  {[25, 64, 120, 250].map((p) => (
                    <button
                      key={p}
                      onClick={() =>
                        onChangeConfig({
                          ...config,
                          ga: {
                            ...config.ga,
                            populationSize: p,
                            eliteCount: Math.max(2, Math.min(p - 2, Math.floor(p * 0.12))),
                          },
                        })
                      }
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                        config.ga.populationSize === p
                          ? 'bg-cyan-500/25 text-cyan-300'
                          : 'bg-slate-900 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                  <span className="ml-1 font-mono font-semibold text-cyan-300">
                    {config.ga.populationSize}
                  </span>
                </div>
              </div>
              <input
                type="range"
                min={8}
                max={250}
                step={2}
                value={config.ga.populationSize}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    ga: { ...config.ga, populationSize: Number(e.target.value) },
                  })
                }
                className="w-full accent-violet-400"
              />
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <label className="space-y-1">
                <div className="flex items-center justify-between text-slate-400">
                  <span className="flex items-center gap-1">
                    {beginnerMode ? 'Experimentierfreude (Rate)' : 'Mutationsrate'}
                    <InfoTip
                      align="left"
                      title="Mutationsrate"
                      body="Wahrscheinlichkeit, mit der jedes einzelne Gewicht beim Vererben verändert wird. Zu hoch = Chaos, zu niedrig = Stillstand."
                      tip="Start: 10–20%, Feinschliff später: 5–10%."
                    />
                  </span>
                  <span className="font-mono text-cyan-300">
                    {(config.ga.mutationRate * 100).toFixed(0)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.01}
                  max={0.8}
                  step={0.01}
                  value={config.ga.mutationRate}
                  onChange={(e) =>
                    onChangeConfig({
                      ...config,
                      ga: { ...config.ga, mutationRate: Number(e.target.value) },
                    })
                  }
                  className="w-full accent-violet-400"
                />
              </label>

              <label className="space-y-1">
                <div className="flex items-center justify-between text-slate-400">
                  <span className="flex items-center gap-1">
                    {beginnerMode ? 'Sprunggröße (Stärke)' : 'Mutationsstärke'}
                    <InfoTip
                      align="right"
                      title="Mutationsstärke (Sigma)"
                      body="Wie stark ein mutiertes Gewicht verschoben wird. Große Werte springen aus lokalen Optima; kleine Werte feilen eine gute KI perfekt aus."
                      tip="Start: 0.30–0.50, später: 0.08–0.15."
                    />
                  </span>
                  <span className="font-mono text-cyan-300">
                    {config.ga.mutationStrength.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.02}
                  max={1.5}
                  step={0.02}
                  value={config.ga.mutationStrength}
                  onChange={(e) =>
                    onChangeConfig({
                      ...config,
                      ga: { ...config.ga, mutationStrength: Number(e.target.value) },
                    })
                  }
                  className="w-full accent-violet-400"
                />
              </label>

              {!beginnerMode && (
                <>
                  <label className="space-y-1">
                    <div className="flex items-center justify-between text-slate-400">
                      <span className="flex items-center gap-1">
                        Elite-Anzahl
                        <InfoTip
                          align="left"
                          title="Elitism (Top-Überlebende)"
                          body="So viele der besten Agents werden 1:1 UNVERÄNDERT in die nächste Generation kopiert, damit Spitzen-Strategien nie verloren gehen."
                          tip="Meist ~10–15% der Population."
                        />
                      </span>
                      <span className="font-mono text-cyan-300">{config.ga.eliteCount}</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={Math.min(50, config.ga.populationSize - 1)}
                      step={1}
                      value={Math.min(config.ga.eliteCount, config.ga.populationSize - 1)}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          ga: { ...config.ga, eliteCount: Number(e.target.value) },
                        })
                      }
                      className="w-full accent-violet-400"
                    />
                  </label>

                  <label className="space-y-1">
                    <div className="flex items-center justify-between text-slate-400">
                      <span className="flex items-center gap-1">
                        Crossover-Rate
                        <InfoTip
                          align="right"
                          title="Crossover (Vererbung)"
                          body="Wahrscheinlichkeit, mit der ein Kind Gewichte von ZWEI erfolgreichen Eltern kombiniert statt nur einen Elternteil zu klonen."
                        />
                      </span>
                      <span className="font-mono text-cyan-300">
                        {(config.ga.crossoverRate * 100).toFixed(0)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={config.ga.crossoverRate}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          ga: { ...config.ga, crossoverRate: Number(e.target.value) },
                        })
                      }
                      className="w-full accent-violet-400"
                    />
                  </label>

                  <label className="col-span-2 space-y-1">
                    <div className="flex items-center justify-between text-slate-400">
                      <span className="flex items-center gap-1">
                        Selektionsdruck (Turniergröße)
                        <InfoTip
                          align="left"
                          title="Tournament Selection"
                          body="Wie viele zufällige Agents pro Elternwahl gegeneinander antreten. Klein (2–3) = mehr Vielfalt; Groß (7–10) = extrem harter Fokus auf die Top-Agents."
                        />
                      </span>
                      <span className="font-mono text-cyan-300">
                        {config.ga.tournamentSize ?? 4}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={2}
                      max={10}
                      step={1}
                      value={config.ga.tournamentSize ?? 4}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          ga: { ...config.ga, tournamentSize: Number(e.target.value) },
                        })
                      }
                      className="w-full accent-violet-400"
                    />
                  </label>
                </>
              )}
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <label className="space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span className="flex items-center gap-1">
                  Learning Rate
                  <InfoTip
                    align="left"
                    title="Learning Rate (Adam)"
                    body="Schrittgröße bei Backpropagation. Zu hoch = Q-Werte schwingen wild hin und her; zu niedrig = extrem langsames Lernen."
                    tip="Guter Standard: 0.001 bis 0.003."
                  />
                </span>
                <span className="font-mono text-cyan-300">{config.dqn.learningRate}</span>
              </div>
              <input
                type="range"
                min={0.0005}
                max={0.01}
                step={0.0005}
                value={config.dqn.learningRate}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    dqn: { ...config.dqn, learningRate: Number(e.target.value) },
                  })
                }
                className="w-full accent-violet-400"
              />
            </label>
            <label className="space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span className="flex items-center gap-1">
                  Gamma (Discount)
                  <InfoTip
                    align="right"
                    title="Gamma (Weitsicht)"
                    body="Wie wichtig zukünftige Belohnungen gegenüber sofortigen sind. 0.99 = extrem langfristig planend, 0.80 = eher kurzfristig."
                  />
                </span>
                <span className="font-mono text-cyan-300">{config.dqn.gamma.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.8}
                max={0.99}
                step={0.01}
                value={config.dqn.gamma}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    dqn: { ...config.dqn, gamma: Number(e.target.value) },
                  })
                }
                className="w-full accent-violet-400"
              />
            </label>
            <label className="space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span className="flex items-center gap-1">
                  Batch-Größe
                  <InfoTip
                    align="left"
                    title="Mini-Batch Size"
                    body="Anzahl zufälliger Erinnerungen aus dem Replay Buffer pro Lernschritt."
                  />
                </span>
                <span className="font-mono text-cyan-300">{config.dqn.batchSize}</span>
              </div>
              <input
                type="range"
                min={16}
                max={128}
                step={16}
                value={config.dqn.batchSize}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    dqn: { ...config.dqn, batchSize: Number(e.target.value) },
                  })
                }
                className="w-full accent-violet-400"
              />
            </label>
            <label className="space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span className="flex items-center gap-1">
                  Epsilon-Decay
                  <InfoTip
                    align="right"
                    title="Epsilon-Abfall"
                    body="Wie schnell die KI von zufälligem Ausprobieren (Exploration) auf ihr gelerntes Wissen (Exploitation) umschaltet."
                  />
                </span>
                <span className="font-mono text-cyan-300">{config.dqn.epsilonDecay}</span>
              </div>
              <input
                type="range"
                min={0.95}
                max={0.998}
                step={0.002}
                value={config.dqn.epsilonDecay}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    dqn: { ...config.dqn, epsilonDecay: Number(e.target.value) },
                  })
                }
                className="w-full accent-violet-400"
              />
            </label>
          </div>
        )}
      </div>
    </div>
  );
};
