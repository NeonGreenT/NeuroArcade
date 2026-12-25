import React from 'react';
import { Trash2 } from 'lucide-react';
import { AlgorithmType, TrainingMetricPoint } from '../ai/types';

export interface SavedRunCurve {
  id: string;
  label: string;
  color: string;
  points: TrainingMetricPoint[];
}

interface MetricsChartProps {
  metrics: TrainingMetricPoint[];
  algorithm: AlgorithmType;
  previousRuns?: SavedRunCurve[];
  onClearHistory?: () => void;
}

export const MetricsChart: React.FC<MetricsChartProps> = ({
  metrics,
  algorithm,
  previousRuns = [],
  onClearHistory,
}) => {
  const W = 440;
  const H = 136;
  const pad = { l: 40, r: 12, t: 12, b: 20 };

  if (metrics.length < 2 && previousRuns.length === 0) {
    return (
      <div className="flex h-[136px] items-center justify-center rounded-xl border border-slate-800/80 bg-[#080d1a] text-xs text-slate-500">
        Warte auf erste abgeschlossene {algorithm === 'ga' ? 'Generationen' : 'Episoden'} für
        Lernkurve…
      </div>
    );
  }

  // Downsample long histories (> 200 pts) so SVG stays 60 FPS even at Gen 10,000+
  const downsample = (pts: TrainingMetricPoint[], maxPts = 200): TrainingMetricPoint[] => {
    if (pts.length <= maxPts) return pts;
    const out: TrainingMetricPoint[] = [];
    const stride = (pts.length - 1) / (maxPts - 1);
    for (let i = 0; i < maxPts; i++) {
      out.push(pts[Math.min(pts.length - 1, Math.round(i * stride))]);
    }
    return out;
  };

  const sampledMetrics = downsample(metrics);
  const sampledRuns = previousRuns.map((r) => ({ ...r, points: downsample(r.points) }));

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < sampledMetrics.length; i++) {
    const m = sampledMetrics[i];
    if (m.bestFitness < minV) minV = m.bestFitness;
    if (m.bestFitness > maxV) maxV = m.bestFitness;
    if (m.avgFitness < minV) minV = m.avgFitness;
    if (m.avgFitness > maxV) maxV = m.avgFitness;
  }
  for (let r = 0; r < sampledRuns.length; r++) {
    const pts = sampledRuns[r].points;
    for (let i = 0; i < pts.length; i++) {
      const v = pts[i].bestFitness;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  if (!Number.isFinite(minV)) {
    minV = 0;
    maxV = 10;
  } else if (maxV <= minV) {
    maxV = minV + 1;
  }

  const maxLen = Math.max(
    2,
    sampledMetrics.length,
    ...sampledRuns.map((r) => r.points.length)
  );

  const innerW = W - pad.l - pad.r;
  const innerH = H - pad.t - pad.b;

  const toX = (i: number, len: number) =>
    pad.l + (i / Math.max(1, len - 1)) * innerW;
  const toY = (v: number) => pad.t + innerH - ((v - minV) / (maxV - minV)) * innerH;

  const buildPath = (pts: TrainingMetricPoint[], key: 'bestFitness' | 'avgFitness') =>
    pts
      .map((m, i) => `${i === 0 ? 'M' : 'L'}${toX(i, maxLen).toFixed(1)},${toY(m[key]).toFixed(1)}`)
      .join(' ');

  const bestPath = sampledMetrics.length >= 2 ? buildPath(sampledMetrics, 'bestFitness') : '';
  const avgPath = sampledMetrics.length >= 2 ? buildPath(sampledMetrics, 'avgFitness') : '';
  const epsPath =
    algorithm === 'dqn' && sampledMetrics.length >= 2
      ? sampledMetrics
          .map((m, i) => {
            const e = m.epsilon ?? 0;
            const y = pad.t + innerH - e * innerH;
            return `${i === 0 ? 'M' : 'L'}${toX(i, maxLen).toFixed(1)},${y.toFixed(1)}`;
          })
          .join(' ')
      : '';

  const last = metrics[metrics.length - 1];

  return (
    <div className="rounded-xl border border-slate-800/80 bg-[#080d1a] p-2.5">
      <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <span className="font-mono uppercase tracking-wider text-slate-400">
          Lernkurve ({algorithm === 'ga' ? 'Fitness / Gen' : 'Reward / Ep · Double DQN'})
        </span>
        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
          {last && <span className="text-cyan-400">Best: {last.bestFitness}</span>}
          {algorithm === 'ga' && last && (
            <span className="text-violet-400">Ø: {last.avgFitness}</span>
          )}
          {algorithm === 'dqn' && last?.loss !== undefined && (
            <span className="text-rose-400">Loss: {last.loss}</span>
          )}
          {algorithm === 'dqn' && last?.epsilon !== undefined && (
            <span className="text-amber-400">ε: {(last.epsilon * 100).toFixed(0)}%</span>
          )}
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {/* Horizontal grid lines */}
        {[0, 0.5, 1].map((t) => {
          const y = pad.t + t * innerH;
          const v = maxV - t * (maxV - minV);
          return (
            <g key={t}>
              <line
                x1={pad.l}
                y1={y}
                x2={W - pad.r}
                y2={y}
                stroke="rgba(51,65,85,0.45)"
                strokeDasharray="3 3"
              />
              <text
                x={pad.l - 5}
                y={y + 3}
                textAnchor="end"
                fontSize="8.5"
                fill="#64748b"
                fontFamily="JetBrains Mono, monospace"
              >
                {v.toFixed(0)}
              </text>
            </g>
          );
        })}

        {/* Ghost comparison runs */}
        {sampledRuns.map((run) =>
          run.points.length >= 2 ? (
            <path
              key={run.id}
              d={buildPath(run.points, 'bestFitness')}
              fill="none"
              stroke={run.color}
              strokeWidth="1.4"
              strokeDasharray="4 3"
              opacity="0.5"
            />
          ) : null
        )}

        {/* DQN Epsilon overlay */}
        {epsPath && (
          <path
            d={epsPath}
            fill="none"
            stroke="#fbbf24"
            strokeWidth="1.2"
            strokeDasharray="2 3"
            opacity="0.65"
          />
        )}

        {algorithm === 'ga' && avgPath && (
          <path d={avgPath} fill="none" stroke="#8b5cf6" strokeWidth="1.5" opacity="0.65" />
        )}
        {bestPath && <path d={bestPath} fill="none" stroke="#22d3ee" strokeWidth="2.1" />}
      </svg>

      {/* Run comparison legend */}
      {previousRuns.length > 0 && (
        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-1.5 text-[10.5px]">
          <div className="flex flex-wrap items-center gap-2 font-mono">
            <span className="text-slate-500">Vergleich:</span>
            {previousRuns.map((r) => (
              <span key={r.id} className="flex items-center gap-1 text-slate-400">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: r.color }}
                />
                {r.label}
              </span>
            ))}
          </div>
          {onClearHistory && (
            <button
              onClick={onClearHistory}
              className="flex items-center gap-1 text-slate-500 hover:text-rose-400"
              title="Vergleichs-Verlauf leeren"
            >
              <Trash2 className="h-3 w-3" /> Verlauf leeren
            </button>
          )}
        </div>
      )}
    </div>
  );
};
