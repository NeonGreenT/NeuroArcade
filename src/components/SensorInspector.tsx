import React from 'react';
import { Eye, EyeOff, Sparkles, Code2 } from 'lucide-react';
import { EventDoc, GameId, SensorDoc } from '../ai/types';
import { GAME_EVENT_DOCS, GAME_SENSOR_DOCS } from '../games/docs';

interface SensorInspectorProps {
  gameId: GameId;
  inputLabels: string[];
  liveObs: number[];
  sensorMask: boolean[];
  liveState: Record<string, number | boolean>;
  onToggleSensor: (idx: number) => void;
  onEnableAllSensors: () => void;
  onOpenRewardFile: () => void;
}

export const SensorInspector: React.FC<SensorInspectorProps> = ({
  gameId,
  inputLabels,
  liveObs,
  sensorMask,
  liveState,
  onToggleSensor,
  onEnableAllSensors,
  onOpenRewardFile,
}) => {
  const sDocs: SensorDoc[] = GAME_SENSOR_DOCS[gameId] ?? [];
  const eDocs: EventDoc[] = GAME_EVENT_DOCS[gameId] ?? [];
  const maskedCount = sensorMask.filter((v) => !v).length;

  return (
    <div className="space-y-3">
      {/* Live Input Sensors with Explanations & Masking */}
      <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] p-3">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-cyan-400">
              <Eye className="h-3.5 w-3.5" />
              Warum diese {inputLabels.length} Inputs? (Live-Sensoren)
            </div>
            <p className="text-[11px] text-slate-400">
              Jeder Sensor ist auf ~<code>-1..1</code> normiert. Klicke das Auge, um einen Sensor
              live „abzukleben“ und seine Wirkung zu testen!
            </p>
          </div>
          {maskedCount > 0 && (
            <button
              onClick={onEnableAllSensors}
              className="shrink-0 rounded-lg bg-cyan-500/20 px-2 py-1 text-[10.5px] text-cyan-300 hover:bg-cyan-500/30"
            >
              Alle an ({maskedCount} aus)
            </button>
          )}
        </div>

        <div className="max-h-[290px] space-y-1.5 overflow-y-auto pr-1">
          {inputLabels.map((label, idx) => {
            const enabled = sensorMask[idx] ?? true;
            const rawVal = enabled ? (liveObs[idx] ?? 0) : 0;
            const doc = sDocs[idx];
            const pct = Math.min(100, Math.abs(rawVal) * 100);
            return (
              <div
                key={idx}
                className={`rounded-lg border px-2.5 py-2 text-xs transition ${
                  enabled
                    ? 'border-slate-800 bg-slate-950/70'
                    : 'border-rose-500/30 bg-rose-950/15 opacity-60'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => onToggleSensor(idx)}
                      title={enabled ? 'Sensor abkleben (auf 0 setzen)' : 'Sensor wieder aktivieren'}
                      className={`rounded p-1 transition ${
                        enabled
                          ? 'text-cyan-400 hover:bg-slate-800'
                          : 'text-rose-400 hover:bg-rose-900/40'
                      }`}
                    >
                      {enabled ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                    </button>
                    <span className="font-mono font-semibold text-slate-200">
                      [{idx}] {label}
                    </span>
                    {doc?.range && (
                      <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                        {doc.range}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full transition-all ${
                          rawVal >= 0 ? 'bg-cyan-400' : 'bg-rose-400'
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span className="w-11 text-right font-mono text-[11px] text-cyan-300">
                      {rawVal.toFixed(2)}
                    </span>
                  </div>
                </div>
                {doc?.why && (
                  <p className="mt-1 pl-7 text-[11px] leading-snug text-slate-400">{doc.why}</p>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Available Events & State for reward.js */}
      <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] p-3">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-emerald-400">
            <Sparkles className="h-3.5 w-3.5" />
            Verfügbare Events & State für reward.js
          </div>
          <button
            onClick={onOpenRewardFile}
            className="flex items-center gap-1 rounded-lg bg-emerald-500/15 px-2 py-1 font-mono text-[10.5px] text-emerald-300 hover:bg-emerald-500/25"
          >
            <Code2 className="h-3 w-3" /> In reward.js nutzen
          </button>
        </div>

        <div className="max-h-[210px] space-y-1.5 overflow-y-auto pr-1">
          {eDocs.map((ev, idx) => {
            const liveVal =
              ev.type === 'state' && ev.key.startsWith('state.')
                ? liveState[ev.key.slice(6)]
                : undefined;
            return (
              <div
                key={idx}
                className="rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1.5 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <code className="font-mono text-[11px] font-semibold text-emerald-300">
                    {ev.key}
                  </code>
                  {liveVal !== undefined && (
                    <span className="font-mono text-[10.5px] text-cyan-300">
                      live: {String(liveVal)}
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-[11px] text-slate-400">{ev.description}</p>
                <code className="mt-1 block rounded bg-slate-900/90 px-1.5 py-0.5 font-mono text-[10px] text-amber-300/90">
                  {ev.example}
                </code>
              </div>
            );
          })}
        </div>

        <div className="mt-2 rounded-lg border border-slate-800/80 bg-slate-950/80 px-2.5 py-2 text-[11px] text-slate-400">
          <strong className="text-slate-200">Eigene Sensoren / Events bauen?</strong> Öffne{' '}
          <code className="text-cyan-300">src/games/{gameId}.ts</code> und ergänze eine Zahl in{' '}
          <code className="text-cyan-300">getObservation()</code> oder ein Flag in{' '}
          <code className="text-emerald-300">events</code> in <code className="text-cyan-300">step()</code>.
        </div>
      </div>
    </div>
  );
};
