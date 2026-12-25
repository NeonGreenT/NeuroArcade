import React, { useEffect, useState } from 'react';
import { X, Brain, GitCompare, Award, Eye, Wrench, BookOpen, Globe, CheckCircle2 } from 'lucide-react';
import { Lang } from '../i18n';

interface AIGuideModalProps {
  open: boolean;
  onClose: () => void;
  initialTab?: GuideTab;
  lang?: Lang;
  neuronStageDone?: boolean;
  onCompleteNeuronStage?: () => void;
}

export type GuideTab =
  | 'basics'
  | 'ga-vs-dqn'
  | 'rewards'
  | 'sensors'
  | 'troubleshoot'
  | 'glossary'
  | 'realworld';

/** Interactive 1-neuron sandbox inside the Help Modal so zero-IT beginners feel Weights & Bias! */
const SingleNeuronDemo: React.FC<{
  lang?: Lang;
  stageDone?: boolean;
  onCompleteStage?: () => void;
}> = ({ lang = 'de', stageDone = false, onCompleteStage }) => {
  const isEn = lang === 'en';
  const [x1, setX1] = useState(1); // Gefahr voraus
  const [x2, setX2] = useState(1); // Apfel voraus
  const [w1, setW1] = useState(-1.0);
  const [w2, setW2] = useState(0.9);
  const [bias, setBias] = useState(0.1);
  const [focus, setFocus] = useState<'x1' | 'w1' | 'x2' | 'w2' | 'b' | null>(null);
  const [interactions, setInteractions] = useState(0);

  const touch = () => setInteractions((n) => n + 1);

  const term1 = x1 * w1;
  const term2 = x2 * w2;
  const z = term1 + term2 + bias;
  const out = Math.tanh(z);
  const pct = Math.round(((out + 1) / 2) * 100);
  // Real mini-challenge for Campaign Stage 1: tune weights/bias so when Danger=1 & Apple=1, neuron strongly avoids (out < -0.5)!
  const challengeMet = interactions >= 1 && x1 === 1 && x2 === 1 && out < -0.5;

  const weightColor = (w: number) =>
    Math.abs(w) < 0.05 ? '#64748b' : w > 0 ? '#22d3ee' : '#fb7185';
  const weightWidth = (w: number) => 1.5 + Math.min(2, Math.abs(w)) * 2.5;

  const outColor = out > 0.25 ? '#34d399' : out < -0.25 ? '#fb7185' : '#94a3b8';
  const outFill =
    out > 0.25
      ? 'rgba(16, 185, 129, 0.22)'
      : out < -0.25
        ? 'rgba(244, 63, 94, 0.22)'
        : 'rgba(148, 163, 184, 0.14)';

  return (
    <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/10 p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-bold uppercase tracking-wider text-emerald-300">
          🧪 Interaktive Mini-Demo: Ein einzelnes Neuron selbst steuern!
        </h3>
        <span className="font-mono text-[11px] text-slate-400">
          Output = tanh(x₁·w₁ + x₂·w₂ + Bias)
        </span>
      </div>
      <p className="mb-3 text-xs text-slate-400">
        Stell dir vor, dieses eine Neuron entscheidet: <strong className="text-white">„Soll ich geradeaus fahren?“</strong>{' '}
        Ziehe an den Reglern oder klicke direkt auf die Sensoren im Schaubild — Linie &amp; Neuron reagieren sofort live!
      </p>

      {/* Visual Live Neuron Diagram */}
      <div className="mb-3 overflow-hidden rounded-xl border border-slate-800/90 bg-[#050914] p-2">
        <svg
          viewBox="0 0 680 215"
          className="h-auto w-full select-none"
          role="img"
          aria-label="Grafische Darstellung eines einzelnen Neurons mit 2 Sensoren, Gewichten, Bias und Output"
        >
          <defs>
            <marker
              id="arrow-out"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill={outColor} />
            </marker>
            <filter id="neuron-glow" x="-40%" y="-40%" width="180%" height="180%">
              <feGaussianBlur stdDeviation="5" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Subtle column headers */}
          <text x="95" y="16" textAnchor="middle" fill="#64748b" fontSize="10" fontFamily="monospace">
            EINGÄNGE (SENSOREN)
          </text>
          <text x="235" y="16" textAnchor="middle" fill="#64748b" fontSize="10" fontFamily="monospace">
            GEWICHTE (SYNAPSEN)
          </text>
          <text x="415" y="16" textAnchor="middle" fill="#64748b" fontSize="10" fontFamily="monospace">
            NEURON (Σ → tanh)
          </text>
          <text x="590" y="16" textAnchor="middle" fill="#64748b" fontSize="10" fontFamily="monospace">
            ENTSCHEIDUNG
          </text>

          {/* Connection w1: x1 -> Neuron */}
          <line
            x1="138"
            y1="72"
            x2="372"
            y2="122"
            stroke={weightColor(w1)}
            strokeWidth={focus === 'w1' ? weightWidth(w1) + 2 : weightWidth(w1)}
            strokeOpacity={x1 === 1 ? 0.95 : 0.28}
            strokeDasharray={x1 === 0 ? '6 5' : undefined}
            strokeLinecap="round"
          />
          {/* w1 label pill */}
          <g transform="translate(240, 86)">
            <rect
              x="-54"
              y="-18"
              width="108"
              height="34"
              rx="8"
              fill="#0b1222"
              stroke={focus === 'w1' ? '#38bdf8' : weightColor(w1)}
              strokeWidth={focus === 'w1' ? 2 : 1}
              strokeOpacity={focus === 'w1' ? 1 : 0.7}
            />
            <text
              x="0"
              y="-3"
              textAnchor="middle"
              fill={weightColor(w1)}
              fontSize="11"
              fontWeight="bold"
              fontFamily="monospace"
            >
              w₁ = {w1 >= 0 ? '+' : ''}{w1.toFixed(2)}
            </text>
            <text x="0" y="10" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
              Signal: {term1 >= 0 ? '+' : ''}{term1.toFixed(2)}
            </text>
          </g>

          {/* Connection w2: x2 -> Neuron */}
          <line
            x1="138"
            y1="168"
            x2="372"
            y2="132"
            stroke={weightColor(w2)}
            strokeWidth={focus === 'w2' ? weightWidth(w2) + 2 : weightWidth(w2)}
            strokeOpacity={x2 === 1 ? 0.95 : 0.28}
            strokeDasharray={x2 === 0 ? '6 5' : undefined}
            strokeLinecap="round"
          />
          {/* w2 label pill */}
          <g transform="translate(240, 162)">
            <rect
              x="-54"
              y="-18"
              width="108"
              height="34"
              rx="8"
              fill="#0b1222"
              stroke={focus === 'w2' ? '#38bdf8' : weightColor(w2)}
              strokeWidth={focus === 'w2' ? 2 : 1}
              strokeOpacity={focus === 'w2' ? 1 : 0.7}
            />
            <text
              x="0"
              y="-3"
              textAnchor="middle"
              fill={weightColor(w2)}
              fontSize="11"
              fontWeight="bold"
              fontFamily="monospace"
            >
              w₂ = {w2 >= 0 ? '+' : ''}{w2.toFixed(2)}
            </text>
            <text x="0" y="10" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
              Signal: {term2 >= 0 ? '+' : ''}{term2.toFixed(2)}
            </text>
          </g>

          {/* Bias node + connection from top into Neuron */}
          <line
            x1="415"
            y1="56"
            x2="415"
            y2="84"
            stroke="#fbbf24"
            strokeWidth={focus === 'b' ? weightWidth(bias) + 2 : Math.max(1.5, weightWidth(bias) * 0.8)}
            strokeOpacity={Math.abs(bias) < 0.05 ? 0.35 : 0.9}
            strokeLinecap="round"
          />
          <g transform="translate(415, 42)">
            <rect
              x="-48"
              y="-14"
              width="96"
              height="26"
              rx="13"
              fill="rgba(251, 191, 36, 0.14)"
              stroke="#fbbf24"
              strokeWidth={focus === 'b' ? 2.2 : 1.2}
            />
            <text
              x="0"
              y="3"
              textAnchor="middle"
              fill="#fde68a"
              fontSize="11"
              fontWeight="bold"
              fontFamily="monospace"
            >
              Bias {bias >= 0 ? '+' : ''}{bias.toFixed(2)}
            </text>
          </g>

          {/* Output arrow: Neuron -> Output node */}
          <line
            x1="460"
            y1="127"
            x2="530"
            y2="127"
            stroke={outColor}
            strokeWidth={2.5 + Math.abs(out) * 3}
            markerEnd="url(#arrow-out)"
          />

          {/* Input Node x1 (clickable!) */}
          <g
            transform="translate(95, 72)"
            onClick={() => {
              setX1((v) => (v === 1 ? 0 : 1));
              touch();
            }}
            className="cursor-pointer"
          >
            <circle
              r="30"
              fill={x1 === 1 ? 'rgba(244, 63, 94, 0.22)' : 'rgba(30, 41, 59, 0.75)'}
              stroke={focus === 'x1' ? '#38bdf8' : x1 === 1 ? '#fb7185' : '#475569'}
              strokeWidth={focus === 'x1' ? 3 : 2}
            />
            <text x="0" y="-4" textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="bold" fontFamily="monospace">
              x₁ = {x1}
            </text>
            <text x="0" y="11" textAnchor="middle" fill={x1 === 1 ? '#fda4af' : '#94a3b8'} fontSize="9.5">
              Gefahr
            </text>
            <text x="0" y="44" textAnchor="middle" fill="#64748b" fontSize="9">
              (klicken: 0/1)
            </text>
          </g>

          {/* Input Node x2 (clickable!) */}
          <g
            transform="translate(95, 168)"
            onClick={() => {
              setX2((v) => (v === 1 ? 0 : 1));
              touch();
            }}
            className="cursor-pointer"
          >
            <circle
              r="30"
              fill={x2 === 1 ? 'rgba(16, 185, 129, 0.22)' : 'rgba(30, 41, 59, 0.75)'}
              stroke={focus === 'x2' ? '#38bdf8' : x2 === 1 ? '#34d399' : '#475569'}
              strokeWidth={focus === 'x2' ? 3 : 2}
            />
            <text x="0" y="-4" textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="bold" fontFamily="monospace">
              x₂ = {x2}
            </text>
            <text x="0" y="11" textAnchor="middle" fill={x2 === 1 ? '#6ee7b7' : '#94a3b8'} fontSize="9.5">
              Apfel
            </text>
          </g>

          {/* Central Neuron (Sum + tanh activation) */}
          <g transform="translate(415, 127)">
            <circle
              r="43"
              fill={outFill}
              stroke={outColor}
              strokeWidth="2.5"
              filter="url(#neuron-glow)"
            />
            <line x1="-26" y1="2" x2="26" y2="2" stroke="#334155" strokeWidth="1" />
            <text x="0" y="-12" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
              Σ (Summe)
            </text>
            <text x="0" y="-1" textAnchor="middle" fill="#67e8f9" fontSize="12" fontWeight="bold" fontFamily="monospace">
              z = {z >= 0 ? '+' : ''}{z.toFixed(2)}
            </text>
            <text x="0" y="17" textAnchor="middle" fill="#e2e8f0" fontSize="10.5" fontFamily="monospace">
              tanh(z)
            </text>
          </g>

          {/* Output Decision Node */}
          <g transform="translate(590, 127)">
            <rect
              x="-54"
              y="-34"
              width="108"
              height="68"
              rx="14"
              fill={outFill}
              stroke={outColor}
              strokeWidth="2"
            />
            <text x="0" y="-10" textAnchor="middle" fill={outColor} fontSize="15" fontWeight="bold" fontFamily="monospace">
              {out >= 0 ? '+' : ''}{out.toFixed(2)}
            </text>
            <text x="0" y="8" textAnchor="middle" fill="#f8fafc" fontSize="10.5" fontWeight="bold">
              {out > 0.25 ? 'Geradeaus!' : out < -0.25 ? 'Ausweichen!' : 'Unentschl.'}
            </text>
            <text x="0" y="23" textAnchor="middle" fill="#94a3b8" fontSize="9" fontFamily="monospace">
              Bereich −1…+1
            </text>
          </g>
        </svg>
        <div className="mt-1 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 text-[10px] text-slate-400">
          <span>
            <span className="inline-block h-2 w-2 rounded-full bg-cyan-400 align-middle" /> Positives Gewicht (verstärkt)
          </span>
          <span>
            <span className="inline-block h-2 w-2 rounded-full bg-rose-400 align-middle" /> Negatives Gewicht (bremst)
          </span>
          <span>
            <span className="inline-block h-2 w-2 rounded-full bg-amber-400 align-middle" /> Bias (Grundstimmung)
          </span>
          <span>Gestrichelt = Sensor ist 0 (kein Signal)</span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <div className="space-y-2 text-xs">
          <div
            onMouseEnter={() => setFocus('x1')}
            onMouseLeave={() => setFocus(null)}
            className="flex items-center justify-between gap-2 rounded-lg bg-slate-950/70 px-2.5 py-1.5"
          >
            <span className="text-slate-300">Sensor x₁ (Gefahr voraus)</span>
            <button
              onClick={() => {
                setX1((v) => (v === 1 ? 0 : 1));
                touch();
              }}
              className={`rounded px-2 py-0.5 font-mono text-[11px] font-semibold ${
                x1 === 1 ? 'bg-rose-500/25 text-rose-300' : 'bg-slate-800 text-slate-400'
              }`}
            >
              {x1 === 1 ? '1 (JA!)' : '0 (Frei)'}
            </button>
          </div>
          <label
            onMouseEnter={() => setFocus('w1')}
            onMouseLeave={() => setFocus(null)}
            className="block rounded-lg bg-slate-950/70 px-2.5 py-1.5"
          >
            <div className="mb-1 flex justify-between font-mono text-[11px]">
              <span className="text-cyan-300">Gewicht w₁ (auf Gefahr)</span>
              <span className={w1 < 0 ? 'text-rose-300' : 'text-cyan-300'}>{w1.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-2}
              max={2}
              step={0.1}
              value={w1}
              onFocus={() => setFocus('w1')}
              onBlur={() => setFocus(null)}
              onChange={(e) => {
                setW1(Number(e.target.value));
                touch();
              }}
              className="w-full accent-cyan-400"
            />
          </label>
          <div
            onMouseEnter={() => setFocus('x2')}
            onMouseLeave={() => setFocus(null)}
            className="flex items-center justify-between gap-2 rounded-lg bg-slate-950/70 px-2.5 py-1.5"
          >
            <span className="text-slate-300">Sensor x₂ (Apfel voraus)</span>
            <button
              onClick={() => {
                setX2((v) => (v === 1 ? 0 : 1));
                touch();
              }}
              className={`rounded px-2 py-0.5 font-mono text-[11px] font-semibold ${
                x2 === 1 ? 'bg-emerald-500/25 text-emerald-300' : 'bg-slate-800 text-slate-400'
              }`}
            >
              {x2 === 1 ? '1 (JA!)' : '0 (Nein)'}
            </button>
          </div>
          <label
            onMouseEnter={() => setFocus('w2')}
            onMouseLeave={() => setFocus(null)}
            className="block rounded-lg bg-slate-950/70 px-2.5 py-1.5"
          >
            <div className="mb-1 flex justify-between font-mono text-[11px]">
              <span className="text-cyan-300">Gewicht w₂ (auf Apfel)</span>
              <span className={w2 < 0 ? 'text-rose-300' : 'text-cyan-300'}>{w2.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-2}
              max={2}
              step={0.1}
              value={w2}
              onFocus={() => setFocus('w2')}
              onBlur={() => setFocus(null)}
              onChange={(e) => {
                setW2(Number(e.target.value));
                touch();
              }}
              className="w-full accent-cyan-400"
            />
          </label>
          <label
            onMouseEnter={() => setFocus('b')}
            onMouseLeave={() => setFocus(null)}
            className="block rounded-lg bg-slate-950/70 px-2.5 py-1.5"
          >
            <div className="mb-1 flex justify-between font-mono text-[11px]">
              <span className="text-amber-300">Bias b (Grundstimmung)</span>
              <span className="text-amber-300">{bias.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-2}
              max={2}
              step={0.1}
              value={bias}
              onFocus={() => setFocus('b')}
              onBlur={() => setFocus(null)}
              onChange={(e) => {
                setBias(Number(e.target.value));
                touch();
              }}
              className="w-full accent-amber-400"
            />
          </label>
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-950/80 p-3.5">
          <div className="space-y-1.5 font-mono text-[11px] text-slate-400">
            <div>Rechnung im Neuron:</div>
            <div className="rounded bg-slate-900 p-2 text-slate-200">
              z = ({x1} × {w1.toFixed(1)}) + ({x2} × {w2.toFixed(1)}) + ({bias.toFixed(1)}) ={' '}
              <span className="font-bold text-cyan-300">{z.toFixed(2)}</span>
            </div>
            <div className="rounded bg-slate-900 p-2 text-slate-200">
              tanh({z.toFixed(2)}) ={' '}
              <span className={`font-bold ${out >= 0 ? 'text-emerald-300' : 'text-rose-300'}`}>
                {out >= 0 ? '+' : ''}
                {out.toFixed(3)}
              </span>
            </div>
          </div>

          <div className="mt-3 space-y-1.5">
            <div className="flex justify-between text-[11px]">
              <span className="text-rose-400">−1 (Bloß nicht!)</span>
              <span className="text-emerald-400">+1 (Unbedingt!)</span>
            </div>
            <div className="h-3 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full transition-all ${out >= 0 ? 'bg-emerald-400' : 'bg-rose-400'}`}
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className="pt-1 text-center text-xs font-semibold text-white">
              {out > 0.25
                ? '✅ Neuron feuert POSITIV → „Geradeaus fahren!“'
                : out < -0.25
                  ? '🛑 Neuron feuert NEGATIV → „Ausweichen!“'
                  : '🤔 Neuron ist unentschlossen (knapp um 0)'}
            </div>
          </div>
        </div>
      </div>

      {/* Campaign Stage 1 Real Interactive Challenge */}
      {onCompleteStage && (
        <div
          className={`mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-2.5 text-xs ${
            stageDone
              ? 'border-emerald-500/40 bg-emerald-950/25 text-emerald-200'
              : challengeMet
                ? 'border-amber-400/50 bg-amber-950/25 text-amber-100'
                : 'border-slate-800 bg-slate-950/70 text-slate-300'
          }`}
        >
          <div className="flex items-center gap-2">
            <CheckCircle2
              className={`h-4 w-4 shrink-0 ${
                stageDone ? 'text-emerald-400' : challengeMet ? 'text-amber-300' : 'text-slate-500'
              }`}
            />
            <span>
              {stageDone
                ? isEn
                  ? 'Campaign Stage 1 completed! You unlocked Stage 2.'
                  : 'Kampagnen-Stufe 1 abgeschlossen! Stufe 2 ist jetzt freigeschaltet.'
                : isEn
                  ? 'Stage 1 Goal: With Danger=1 & Apple=1, adjust the weights/bias so the neuron safely avoids (Output < −0.50).'
                  : 'Ziel für Stufe 1: Stelle die Gewichte/Bias so ein, dass das Neuron bei Gefahr=1 & Apfel=1 sicher ausweicht (Output < −0,50).'}
            </span>
          </div>
          {!stageDone && (
            <button
              onClick={onCompleteStage}
              disabled={!challengeMet}
              className="rounded-lg bg-gradient-to-r from-amber-400 to-emerald-400 px-3 py-1 font-mono text-[11px] font-bold text-slate-950 shadow transition hover:from-amber-300 hover:to-emerald-300 disabled:cursor-not-allowed disabled:opacity-35"
            >
              {isEn ? '✓ Complete Stage 1' : '✓ Stufe 1 abschließen'}
            </button>
          )}
        </div>
      )}
    </div>
  );
};

export const AIGuideModal: React.FC<AIGuideModalProps> = ({
  open,
  onClose,
  initialTab = 'basics',
  lang = 'de',
  neuronStageDone = false,
  onCompleteNeuronStage,
}) => {
  const [tab, setTab] = useState<GuideTab>(initialTab);

  useEffect(() => {
    if (open) setTab(initialTab);
  }, [open, initialTab]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const tabs: { id: GuideTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
    { id: 'basics', label: '1. Neuronales Netz', icon: Brain },
    { id: 'ga-vs-dqn', label: '2. GA vs. DQN', icon: GitCompare },
    { id: 'rewards', label: '3. Reward-Scaling', icon: Award },
    { id: 'sensors', label: '4. Sensoren & Events', icon: Eye },
    { id: 'troubleshoot', label: '5. Spickzettel', icon: Wrench },
    { id: 'glossary', label: '6. Glossar', icon: BookOpen },
    { id: 'realworld', label: '7. Echte Welt (CSV)', icon: Globe },
  ];

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="flex max-h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-cyan-500/35 bg-[#070c18] shadow-2xl shadow-cyan-950/50"
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 bg-slate-950/80 px-5 py-3.5">
          <div>
            <h2 className="text-base font-bold text-white">
              NeuroArcade KI-Akademie — Von 0 zum KI-Ersteller
            </h2>
            <p className="text-xs text-slate-400">
              Kompaktes Praxiswissen ohne Mathe-Overkill — alles direkt im Lab ausprobierbar
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Tabs */}
        <div className="flex flex-wrap gap-1.5 border-b border-slate-800 bg-slate-950/40 px-4 py-2.5">
          {tabs.map((t) => {
            const Icon = t.icon;
            const active = tab === t.id;
            return (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {t.label}
              </button>
            );
          })}
        </div>

        {/* Content */}
        <div className="flex-1 space-y-4 overflow-y-auto p-5 text-sm leading-relaxed text-slate-300">
          {tab === 'basics' && (
            <div className="space-y-4">
              <div className="rounded-xl border border-cyan-500/25 bg-cyan-950/15 p-4">
                <h3 className="mb-1 font-semibold text-cyan-300">
                  Wie denkt ein Neuronales Netz in 30 Sekunden?
                </h3>
                <p className="text-xs text-slate-300">
                  Ein Neuronales Netz ist im Kern eine riesige, lernfähige Formel:{' '}
                  <strong className="text-white">Sensoren (Zahlen rein)</strong> → multipliziert mit{' '}
                  <strong className="text-cyan-300">Gewichten</strong> → durch{' '}
                  <strong className="text-violet-300">Hidden Layers</strong> kombiniert →{' '}
                  <strong className="text-emerald-300">Aktion (höchster Output gewinnt)</strong>.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="mb-1 font-mono text-xs font-semibold text-amber-300">
                    1. architecture.json
                  </div>
                  <p className="text-xs text-slate-400">
                    Die <strong className="text-slate-200">Anatomie des Gehirns</strong>: Wie viele
                    Hidden Layers, wie viele Neuronen, welche Aktivierungsfunktion und wie stark
                    mutiert/gelernt wird.
                  </p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="mb-1 font-mono text-xs font-semibold text-emerald-300">
                    2. reward.js
                  </div>
                  <p className="text-xs text-slate-400">
                    Die <strong className="text-slate-200">Motivation</strong>: Du sagst der KI
                    nicht <em>wie</em> sie spielen soll, sondern nur <em>was</em> gut (+Punkte) und
                    was schlecht (−Punkte) ist!
                  </p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="mb-1 font-mono text-xs font-semibold text-cyan-300">
                    3. agent.js
                  </div>
                  <p className="text-xs text-slate-400">
                    Die <strong className="text-slate-200">Entscheidungslogik (Policy)</strong>:
                    Nimmt die Netz-Outputs und entscheidet, welche Taste gedrückt wird (z. B. Argmax
                    oder Zufalls-Exploration).
                  </p>
                </div>
              </div>

              <SingleNeuronDemo
                lang={lang}
                stageDone={neuronStageDone}
                onCompleteStage={onCompleteNeuronStage}
              />

              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Aktivierungsfunktionen einfach erklärt
                </h4>
                <ul className="space-y-1.5 text-xs text-slate-300">
                  <li>
                    <code className="text-cyan-300">relu</code>: Alles unter 0 wird 0, positive Werte
                    bleiben. <strong>Standard für Hidden Layers</strong> (schnell & stabil).
                  </li>
                  <li>
                    <code className="text-cyan-300">tanh</code>: Quetscht Werte sauber zwischen{' '}
                    <code>-1</code> und <code>+1</code>. <strong>Super für GA & Steuerung</strong>{' '}
                    (Links = −1, Rechts = +1).
                  </li>
                  <li>
                    <code className="text-cyan-300">leakyRelu</code>: Wie ReLU, lässt aber negative
                    Werte leicht durch (verhindert „tote Neuronen“ bei DQN).
                  </li>
                  <li>
                    <code className="text-cyan-300">linear</code>: Keine Verformung.{' '}
                    <strong>Pflicht als Output-Layer bei DQN</strong>, weil Q-Werte beliebig hoch
                    oder negativ werden können!
                  </li>
                </ul>
              </div>
            </div>
          )}

          {tab === 'ga-vs-dqn' && (
            <div className="space-y-4">
              <p className="text-xs text-slate-300">
                NeuroArcade bietet zwei komplett verschiedene Wege, wie ein Neuronales Netz lernt:
              </p>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-cyan-500/35 bg-cyan-950/15 p-4">
                  <div className="mb-2 flex items-center justify-between">
                    <h3 className="font-bold text-cyan-300">Neuroevolution (GA)</h3>
                    <span className="rounded bg-cyan-500/20 px-2 py-0.5 font-mono text-[10px] text-cyan-200">
                      DARWIN-PRINZIP
                    </span>
                  </div>
                  <p className="mb-2 text-xs text-slate-300">
                    Startet <strong>25 bis 250 zufällige Gehirne gleichzeitig</strong>. Alle spielen
                    parallel. Die Besten (<strong>Elite</strong>) überleben, mischen ihre Gewichte (
                    <strong>Crossover</strong>) und bekommen zufällige kleine Änderungen (
                    <strong>Mutation</strong>) für die nächste Generation.
                  </p>
                  <ul className="space-y-1 text-xs text-slate-400">
                    <li>✅ Extrem visuell (du siehst dutzende Agents gleichzeitig lernen)</li>
                    <li>✅ Perfekt für Multi-Core (8 Threads!) & schnelle Erfolge</li>
                    <li>✅ Verzeiht ungenaue Rewards viel besser</li>
                    <li>⚠️ Bei riesigen Netzen (&gt; 50.000 Parameter) zu langsam</li>
                  </ul>
                </div>

                <div className="rounded-xl border border-violet-500/35 bg-violet-950/15 p-4">
                  <div className="mb-2 flex items-center justify-between">
                    <h3 className="font-bold text-violet-300">Deep RL (DQN)</h3>
                    <span className="rounded bg-violet-500/20 px-2 py-0.5 font-mono text-[10px] text-violet-200">
                      BACKPROPAGATION
                    </span>
                  </div>
                  <p className="mb-2 text-xs text-slate-300">
                    Trainiert <strong>ein einzelnes Gehirn</strong> per Mathe-Gradienten (Adam
                    Optimizer). Es speichert tausende Spielzüge im{' '}
                    <strong>Replay Buffer</strong>, probiert anfangs viel zufällig aus (
                    <strong>Epsilon ε</strong>) und lernt für jede Aktion den langfristigen Wert (
                    <strong>Q-Wert</strong>).
                  </p>
                  <ul className="space-y-1 text-xs text-slate-400">
                    <li>✅ Echte moderne KI-Technik (wie DeepMind Atari / PyTorch)</li>
                    <li>✅ Skaliert auch auf große Netze und komplexe Probleme</li>
                    <li>⚠️ Empfindlicher bei Hyperparametern & Reward-Scaling</li>
                    <li>⚠️ Braucht am Anfang Geduld, bis Epsilon (ε) sinkt</li>
                  </ul>
                </div>
              </div>

              <div className="rounded-xl border border-emerald-500/25 bg-emerald-950/15 p-3 text-xs text-emerald-200">
                <strong>Empfehlung zum Starten:</strong> Beginne mit{' '}
                <strong>Neuroevolution (GA)</strong> + <strong>100 Agents</strong> +{' '}
                <strong>Multi-Core</strong> + <strong>Auto-Tune</strong>. Wenn du das Gefühl für
                Rewards & Sensoren hast, schalte oben auf <strong>Deep RL (DQN)</strong> um und
                vergleiche!
              </div>
            </div>
          )}

          {tab === 'rewards' && (
            <div className="space-y-3 text-xs">
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <h3 className="mb-1 font-semibold text-amber-300">
                  1. Die Feiglings-Falle (Warum Tod = −1000 schlecht ist)
                </h3>
                <p className="text-slate-300">
                  Wenn ein Apfel <code>+1</code> gibt und Sterben <code>-1000</code>, gewinnt ein
                  Agent der nichts tut (<code>0</code>) haushoch gegen einen mutigen Jäger der 10
                  Äpfel frisst und irgendwann stirbt (<code>-990</code>). Halte die Todesstrafe
                  immer ungefähr bei <strong>0,5× bis 1,5× eines Hauptziels</strong>!
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <h3 className="mb-1 font-semibold text-cyan-300">
                  2. Die Budget-Rechnung gegen Reward-Hacking
                </h3>
                <p className="text-slate-300">
                  Überschlage immer, wie viel Kleinkram in 100 Schritten zusammenkommt. Wenn{' '}
                  <code>Überleben = +1</code> pro Schritt ist und <code>Apfel = +5</code>, fährt die
                  KI einfach 100 Schritte im Kreis (<code>+100</code>) statt Äpfel zu jagen!
                  Schritt-Belohnungen immer winzig halten (<code>0.02</code> bis <code>0.3</code>).
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <h3 className="mb-1 font-semibold text-violet-300">
                  3. Bei DQN niemals riesige Zahlen (−999999)
                </h3>
                <p className="text-slate-300">
                  Backpropagation quadriert Fehler – riesige Rewards sprengen die Gewichte. Bleib
                  grob im Bereich <code>-50</code> bis <code>+50</code>.
                </p>
              </div>
            </div>
          )}

          {tab === 'sensors' && (
            <div className="space-y-3 text-xs">
              <div className="rounded-xl border border-cyan-500/25 bg-cyan-950/15 p-4">
                <h3 className="mb-1 font-semibold text-cyan-300">
                  Warum Sensoren (Feature Engineering) wichtiger sind als 10 Hidden Layers
                </h3>
                <p className="text-slate-300">
                  Ein Neuronales Netz sieht das Spiel <strong>nicht mit Augen</strong>, sondern nur
                  über das Zahlen-Array aus <code>getObservation()</code>. Je direkter diese Zahlen
                  zur Steuerung passen (z. B. <strong>Ego-Perspektive</strong> bei Snake: „Apfel
                  rechts von mir“ statt „Apfel im Süden“), desto schneller lernt das Netz!
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <h4 className="mb-1.5 font-semibold text-white">
                  Wie du Sensoren testen & eigene hinzufügen kannst:
                </h4>
                <ul className="space-y-1.5 text-slate-300">
                  <li>
                    • Im Tab <strong>„Sensoren & Events“</strong> rechts kannst du jeden Sensor live
                    beobachten, seine Begründung lesen und ihn per Checkbox <strong>abkleben</strong>{' '}
                    (auf 0 setzen), um zu testen, wie wichtig er wirklich ist!
                  </li>
                  <li>
                    • Dort siehst du auch <strong>alle verfügbaren Events & State-Felder</strong>,
                    die du direkt in <code>reward.js</code> abfragen kannst.
                  </li>
                  <li>
                    • <strong>Eigene Sensoren/Events programmieren:</strong> Jedes Spiel lebt in
                    einer einzigen Datei unter <code>src/games/&lt;spiel&gt;.ts</code> – dort
                    einfach in <code>getObservation()</code> eine Zahl (ideal zwischen{' '}
                    <code>-1</code> und <code>1</code>) oder in <code>step()</code> ein neues{' '}
                    <code>events.meinEvent = true</code> ergänzen!
                  </li>
                </ul>
              </div>
            </div>
          )}

          {tab === 'troubleshoot' && (
            <div className="space-y-2.5 text-xs">
              {[
                {
                  q: 'KI dreht sich nur im Kreis oder zittert auf der Stelle',
                  a: 'Überlebens-Bonus pro Schritt ist zu hoch ODER Todesstrafe zu extrem. Senke den Schritt-Bonus (oder mach ihn leicht negativ wie -0.02) und erhöhe die Ziel-Belohnung.',
                },
                {
                  q: 'Score stagniert seit 20+ Generationen auf einem Plateau',
                  a: 'Schalte „Auto-Tune“ ein, erhöhe die Population auf 100–200 (mit Multi-Core!) oder reduziere das Netz auf 1 schlanken Hidden Layer (12–16 Neuronen).',
                },
                {
                  q: 'Die KI wird nach gutem Start plötzlich wieder schlechter',
                  a: 'Im GA: Mutationsstärke zu hoch (senke auf 0.08–0.15) oder Elite-Anzahl zu klein (mind. 4–8). Im DQN: Learning Rate halbieren (z. B. 0.001).',
                },
                {
                  q: 'Best-Score und Durchschnitts-Score (Ø) liegen fast gleichauf (zu eng konvergiert)',
                  a: 'Alle Agents sind fast identische Klone derselben Strategie („genetische Inzucht“ → hohes Plateau-Risiko). Lösung: Mutationsrate/-stärke erhöhen, Turniergröße senken (z. B. auf 2–3) oder Auto-Tune einschalten.',
                },
                {
                  q: 'Best-Score ist hoch, aber Durchschnitts-Score (Ø) bleibt winzig (zu großer Abstand)',
                  a: 'Entweder zerstört eine zu starke Mutation fast alle Kinder der Elite, ODER der Best-Score war nur ein Glückstreffer auf einem Seed. Lösung: Mutationsstärke senken (0.10–0.20), Elite leicht erhöhen und mit „Test-Seeds“ prüfen.',
                },
                {
                  q: 'Was ist das gesunde Verhältnis zwischen Best und Ø?',
                  a: 'Ideal klettert der Ø-Score stetig mit und liegt grob bei 35 %–75 % des Gen-Best-Scores: genug Stabilität durch die Elite, aber noch genug Streuung für neue Entdeckungen.',
                },
                {
                  q: 'Es trainiert mir zu langsam',
                  a: 'Klicke oben auf „Multi-Core“ + Population 100–200! Dann rechnet deine CPU auf fast allen verfügbaren Threads gleichzeitig.',
                },
              ].map((item, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5"
                >
                  <div className="mb-1 font-semibold text-rose-300">Problem: {item.q}</div>
                  <div className="text-slate-300">
                    <strong className="text-emerald-300">Lösung:</strong> {item.a}
                  </div>
                </div>
              ))}
            </div>
          )}

          {tab === 'glossary' && (
            <div className="space-y-3 text-xs">
              <div className="rounded-xl border border-cyan-500/25 bg-cyan-950/15 p-3.5 text-slate-300">
                Alle Fachbegriffe & Regler aus NeuroArcade in <strong className="text-white">einfachem Klartext</strong> — ideal zum Nachschlagen ohne Informatik-Studium.
              </div>
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                {[
                  {
                    term: 'Gewicht (Weight) & Bias',
                    plain: 'Gewichte sitzen auf den Linien (wie wichtig ist dieser Sensor?). Der Bias sitzt im Neuron (Grund-Schwelle ab wann es feuert). Lernen = diese Zahlen optimieren.',
                  },
                  {
                    term: 'Hidden Layer (Versteckte Schicht)',
                    plain: 'Die „Denk-Experten“ zwischen Augen (Sensoren) und Händen (Aktionen). Schon 10 Neuronen reichen bei guten Sensoren für perfekten Snake-Board-Clear!',
                  },
                  {
                    term: 'Population (Agents)',
                    plain: 'Wie viele KIs gleichzeitig pro Generation ausprobiert werden. Mehr Agents = höhere Chance auf Genies, braucht aber mehr Rechenzeit (Multi-Core nutzen!).',
                  },
                  {
                    term: 'Elite-Anzahl',
                    plain: 'Die besten X KIs einer Generation werden 1:1 unverändert in die nächste übernommen — damit beste Strategien niemals verloren gehen.',
                  },
                  {
                    term: 'Mutationsrate & -stärke',
                    plain: 'Experimentierfreude! Rate = wie viele Gewichte verändert werden; Stärke = wie stark daran gedreht wird. Am Anfang höher, zum Feinschliff ganz klein (2 %).',
                  },
                  {
                    term: 'Crossover-Rate',
                    plain: 'Wie oft zwei gute Eltern-Netze gemischt werden. Bei kleinen Netzen oft niedrig halten (0–30 %), da Mischen feine Strategien zerreißt.',
                  },
                  {
                    term: 'Turniergröße (Selektionsdruck)',
                    plain: 'Wie streng ausgewählt wird: Bei 5 treten 5 zufällige Agents an, der Beste darf sich fortpflanzen. Hoch = schneller, aber weniger Vielfalt.',
                  },
                  {
                    term: 'Overfitting (Auswendiglernen)',
                    plain: 'Die KI glänzt nur auf Trainings-Seeds, scheitert aber auf neuen „Test-Seeds“. Lösung: kleinere Netze und rotierende Seeds!',
                  },
                  {
                    term: 'Encoder vs. Policy Head',
                    plain: 'Sensoren (oder bei Bild-KIs ein CNN) komprimieren die Welt auf wenige Zahlen (Encoder). Unser kleines Netz dahinter trifft die Entscheidung (Policy Head).',
                  },
                  {
                    term: 'Supervised Learning vs. RL / GA',
                    plain: 'Supervised (im Daten-Lab): KI lernt aus Beispielen mit bekannter Lösung (z. B. CSV). RL/GA (in Spielen): KI probiert selbst aus und lernt aus Belohnungen.',
                  },
                ].map((g) => (
                  <div
                    key={g.term}
                    className="rounded-xl border border-slate-800 bg-slate-950/60 p-3"
                  >
                    <div className="mb-1 font-semibold text-cyan-300">{g.term}</div>
                    <p className="text-slate-400">{g.plain}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {tab === 'realworld' && (
            <div className="space-y-3 text-xs">
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4">
                <h3 className="mb-1 text-sm font-bold text-emerald-300">
                  Vom Minigame zur echten Welt — dein nächster Schritt!
                </h3>
                <p className="text-slate-300">
                  Sobald du im Spiel verstanden hast, wie Sensoren, Hidden Layers und Gewichte
                  zusammenspielen, kannst du genau dasselbe Wissen im{' '}
                  <strong className="text-white">📊 Daten-Lab (oben in der Leiste)</strong> auf
                  echte Alltags- und Job-Daten anwenden:
                </p>
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
                  <div className="mb-1 font-semibold text-cyan-300">1. 2D-Entscheidungsgrenze</div>
                  <p className="text-slate-400">
                    Mal eigene Punkte auf die Fläche (XOR, Kreise, Spiralen) und sieh live in Farbe,
                    wie Hidden Layers krumme Trennlinien formen — der beste visuelle Aha-Effekt für
                    Neuronale Netze!
                  </p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
                  <div className="mb-1 font-semibold text-amber-300">2. Echte CSV-Dateien</div>
                  <p className="text-slate-400">
                    Lade eigene Tabellen (Immobilien, Sensordaten, Kunden, Wetter) oder nutze die
                    eingebauten Beispiel-Datensätze. NeuroArcade normalisiert automatisch, trainiert
                    per Adam und zeigt dir Feature-Wichtigkeit + Live-Vorhersagen!
                  </p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
                  <div className="mb-1 font-semibold text-emerald-300">3. Export (.JS / .PY / .C)</div>
                  <p className="text-slate-400">
                    Exportiere dein fertiges Netz mit 1 Klick als eigenständigen Code ohne
                    Abhängigkeiten — direkt nutzbar in Webseiten (JS), Python-Skripten oder sogar
                    auf einem 3€-ESP32 / Arduino (C-Header)!
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
