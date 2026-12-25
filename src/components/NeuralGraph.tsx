import React, { useState } from 'react';
import { NetworkSnapshot } from '../ai/types';

interface NeuralGraphProps {
  snapshot: NetworkSnapshot | null;
  inputLabels: string[];
  actionLabels: string[];
  compact?: boolean;
  /** Optional input saliency attribution callback for the clicked/winning output */
  onComputeSaliency?: (outputIdx: number) => number[] | null;
}

export const NeuralGraph: React.FC<NeuralGraphProps> = ({
  snapshot,
  inputLabels,
  actionLabels,
  compact = false,
  onComputeSaliency,
}) => {
  const [selectedOut, setSelectedOut] = useState<number | null>(null);

  if (!snapshot) {
    return (
      <div className="flex h-56 items-center justify-center rounded-xl border border-slate-800/80 bg-slate-950/60 text-xs text-slate-500">
        Kein aktives Netzwerk
      </div>
    );
  }

  const W = 620;
  const H = compact ? 270 : 330;
  const padLeft = 132;
  const padRight = 152;
  const padY = 20;
  const numLayers = snapshot.layerSizes.length;
  const maxNodesDisplay = 16;

  const layers = snapshot.layerSizes.map((size, lIdx) => {
    const shown = Math.min(size, maxNodesDisplay);
    const x =
      numLayers === 1
        ? W / 2
        : padLeft + (lIdx / (numLayers - 1)) * (W - padLeft - padRight);
    const usableH = H - padY * 2;
    const stepY = shown > 1 ? usableH / (shown - 1) : 0;
    return Array.from({ length: shown }, (_, nIdx) => ({
      x,
      y: shown === 1 ? H / 2 : padY + nIdx * stepY,
      val: snapshot.activations[lIdx]?.[nIdx] ?? 0,
      index: nIdx,
    }));
  });

  const lastLayer = snapshot.activations[numLayers - 1] ?? [];
  let winIdx = 0;
  let winVal = -Infinity;
  for (let i = 0; i < lastLayer.length; i++) {
    if (lastLayer[i] > winVal) {
      winVal = lastLayer[i];
      winIdx = i;
    }
  }

  // Softmax probabilities for clean Action-Confidence bars
  let maxLogit = -Infinity;
  for (const v of lastLayer) if (v > maxLogit) maxLogit = v;
  const exps = lastLayer.map((v) => Math.exp((v - maxLogit) * 2));
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
  const probs = exps.map((e) => e / sumExp);

  const inspectIdx = selectedOut !== null && selectedOut < lastLayer.length ? selectedOut : winIdx;
  const saliency = !compact && onComputeSaliency ? onComputeSaliency(inspectIdx) : null;
  const topDrivers = saliency
    ? saliency
        .map((score, idx) => ({ idx, label: inputLabels[idx] ?? `In ${idx}`, score }))
        .sort((a, b) => Math.abs(b.score) - Math.abs(a.score))
        .slice(0, 3)
    : [];

  return (
    <div className="space-y-2 rounded-xl border border-slate-800/80 bg-[#080d1a] p-2.5">
      <div className="flex items-center justify-between px-1 text-[11px] text-slate-400">
        <span className="font-mono uppercase tracking-wider text-cyan-400/90">
          Live Neural Topology ({snapshot.layerSizes.join(' → ')})
        </span>
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-full bg-cyan-400" /> +Gewicht
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-full bg-rose-400" /> −Gewicht
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full select-none">
        {layers.slice(0, -1).map((fromLayer, lIdx) => {
          const toLayer = layers[lIdx + 1];
          const wMat = snapshot.weights[lIdx];
          if (!wMat) return null;
          return fromLayer.map((fn) =>
            toLayer.map((tn) => {
              const w = wMat[tn.index]?.[fn.index] ?? 0;
              const absW = Math.min(1, Math.abs(w) / 1.5);
              if (absW < 0.08) return null;
              const stroke = w >= 0 ? 'rgba(34, 211, 238,' : 'rgba(251, 113, 133,';
              return (
                <line
                  key={`${lIdx}-${fn.index}-${tn.index}`}
                  x1={fn.x}
                  y1={fn.y}
                  x2={tn.x}
                  y2={tn.y}
                  stroke={`${stroke}${(0.12 + absW * 0.55).toFixed(2)})`}
                  strokeWidth={0.6 + absW * 1.6}
                />
              );
            })
          );
        })}

        {layers.map((layer, lIdx) =>
          layer.map((n) => {
            const clamped = Math.max(-1, Math.min(1, n.val));
            const intensity = Math.abs(clamped);
            const isOutput = lIdx === numLayers - 1;
            const isWinner = isOutput && n.index === winIdx;
            const fill = isWinner
              ? '#10b981'
              : clamped >= 0
                ? `rgba(34, 211, 238, ${0.18 + intensity * 0.82})`
                : `rgba(251, 113, 133, ${0.18 + intensity * 0.82})`;

            return (
              <g
                key={`n-${lIdx}-${n.index}`}
                className={isOutput ? 'cursor-pointer' : undefined}
                onClick={() => isOutput && setSelectedOut(n.index)}
              >
                <circle
                  cx={n.x}
                  cy={n.y}
                  r={isWinner ? 7.5 : 5.5}
                  fill={fill}
                  stroke={isWinner ? '#6ee7b7' : '#334155'}
                  strokeWidth={isWinner ? 2 : 1}
                />
                {lIdx === 0 && inputLabels[n.index] && (
                  <text
                    x={n.x - 10}
                    y={n.y + 3}
                    textAnchor="end"
                    fontSize="9"
                    fill="#94a3b8"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {inputLabels[n.index].slice(0, 19)}
                  </text>
                )}
                {isOutput && actionLabels[n.index] && (
                  <text
                    x={n.x + 11}
                    y={n.y + 3}
                    textAnchor="start"
                    fontSize="9.5"
                    fontWeight={isWinner ? 700 : 400}
                    fill={isWinner ? '#34d399' : '#94a3b8'}
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {actionLabels[n.index]} ({n.val.toFixed(2)})
                  </text>
                )}
              </g>
            );
          })
        )}
      </svg>

      {/* Action-Confidence / Q-Value Bar Strip */}
      {!compact && lastLayer.length > 0 && (
        <div className="space-y-1.5 border-t border-slate-800/80 pt-2">
          <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-500">
            <span>Action Confidence / Q-Werte (Klick für Input-Saliency)</span>
            <span className="font-mono text-emerald-400">
              Gewinner: {actionLabels[winIdx] ?? `#${winIdx}`}
            </span>
          </div>
          <div className="grid grid-cols-1 gap-1">
            {lastLayer.map((val, idx) => {
              const pct = Math.round((probs[idx] ?? 0) * 100);
              const isWin = idx === winIdx;
              const isInspected = idx === inspectIdx;
              return (
                <button
                  key={idx}
                  onClick={() => setSelectedOut(idx)}
                  className={`flex items-center gap-2 rounded-lg px-2 py-1 text-left font-mono text-[10.5px] transition ${
                    isInspected
                      ? 'bg-cyan-500/15 ring-1 ring-cyan-500/40'
                      : 'bg-slate-950/60 hover:bg-slate-900'
                  }`}
                >
                  <span
                    className={`w-28 truncate ${isWin ? 'font-bold text-emerald-300' : 'text-slate-300'}`}
                  >
                    {actionLabels[idx] ?? `Aktion ${idx}`}
                  </span>
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full transition-all ${isWin ? 'bg-emerald-400' : 'bg-cyan-500/70'}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="w-12 text-right text-slate-400">{val.toFixed(2)}</span>
                  <span className="w-8 text-right text-cyan-300">{pct}%</span>
                </button>
              );
            })}
          </div>

          {/* Input-Saliency Top-3 Drivers (fixed 3-column grid — zero layout shift) */}
          {onComputeSaliency && (
            <div className="rounded-lg border border-cyan-500/20 bg-cyan-950/15 px-2.5 py-1.5 text-[10.5px]">
              <div className="mb-1 truncate font-mono text-[10px] uppercase text-cyan-300">
                Input-Saliency für „{actionLabels[inspectIdx] ?? `#${inspectIdx}`}“ — Top-3 Sensoren:
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {[0, 1, 2].map((slot) => {
                  const d = topDrivers[slot];
                  if (!d) {
                    return (
                      <span
                        key={slot}
                        className="flex h-5 items-center justify-center rounded bg-slate-900/50 px-1.5 font-mono text-[10px] text-slate-600"
                      >
                        —
                      </span>
                    );
                  }
                  return (
                    <span
                      key={slot}
                      title={`${d.label}: ${d.score >= 0 ? '+' : ''}${d.score.toFixed(3)}`}
                      className={`flex h-5 items-center justify-between gap-1 overflow-hidden rounded px-1.5 font-mono text-[10px] tabular-nums ${
                        d.score >= 0
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : 'bg-rose-500/15 text-rose-300'
                      }`}
                    >
                      <span className="truncate">{d.label}</span>
                      <span className="shrink-0">
                        {d.score >= 0 ? '+' : ''}
                        {d.score.toFixed(2)}
                      </span>
                    </span>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
