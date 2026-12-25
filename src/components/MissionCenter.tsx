import React, { useState } from 'react';
import { Bug, CheckCircle2, Lightbulb, Play, X } from 'lucide-react';
import { DEBUG_MISSIONS, DebugMission } from '../games/missions';

interface MissionCenterProps {
  activeMissionId: string | null;
  solvedIds: string[];
  onStartMission: (m: DebugMission) => void;
  onExitMission: () => void;
}

export const MissionCenter: React.FC<MissionCenterProps> = ({
  activeMissionId,
  solvedIds,
  onStartMission,
  onExitMission,
}) => {
  const [showHint, setShowHint] = useState(false);
  const active = DEBUG_MISSIONS.find((m) => m.id === activeMissionId) ?? null;

  return (
    <div className="rounded-2xl border border-slate-800/80 bg-[#080d1a] p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-400">
          <Bug className="h-4 w-4" />
          Fix-the-AI Missionen — Kaputte KIs diagnostizieren & heilen ({solvedIds.length}/
          {DEBUG_MISSIONS.length})
        </div>
        {active && (
          <button
            onClick={() => {
              setShowHint(false);
              onExitMission();
            }}
            className="flex items-center gap-1 rounded-lg bg-slate-900 px-2 py-0.5 text-[11px] text-slate-400 hover:text-white"
          >
            <X className="h-3 w-3" /> Mission verlassen
          </button>
        )}
      </div>

      {/* Active Mission Briefing Banner */}
      {active && (
        <div
          className={`mb-2.5 rounded-xl border p-3 text-xs ${
            solvedIds.includes(active.id)
              ? 'border-emerald-500/50 bg-emerald-950/25'
              : 'border-amber-500/40 bg-amber-950/20'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="font-semibold text-white">
              Mission {active.number}: {active.title}{' '}
              <span className="ml-1 rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                {active.concept}
              </span>
            </div>
            {solvedIds.includes(active.id) ? (
              <span className="flex items-center gap-1 rounded-full bg-emerald-500/20 px-2.5 py-0.5 font-mono text-[11px] font-bold text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" /> GELÖST!
              </span>
            ) : (
              <button
                onClick={() => setShowHint((h) => !h)}
                className="flex items-center gap-1 rounded-lg bg-amber-500/15 px-2 py-0.5 text-[11px] text-amber-300 hover:bg-amber-500/25"
              >
                <Lightbulb className="h-3.5 w-3.5" /> {showHint ? 'Tipp ausblenden' : 'Tipp zeigen'}
              </button>
            )}
          </div>
          <p className="mt-1.5 text-slate-300">
            <strong className="text-rose-300">Symptom:</strong> {active.symptom}
          </p>
          <p className="mt-1 text-slate-200">
            <strong className="text-emerald-300">Ziel:</strong> {active.goalText}
          </p>
          {showHint && (
            <div className="mt-2 rounded-lg border border-amber-500/30 bg-slate-950/80 px-2.5 py-1.5 text-[11px] text-amber-200">
              <strong>Tipp:</strong> {active.hint}
            </div>
          )}
        </div>
      )}

      {/* 4 Mission Cards */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {DEBUG_MISSIONS.map((m) => {
          const isSolved = solvedIds.includes(m.id);
          const isActive = activeMissionId === m.id;
          return (
            <div
              key={m.id}
              className={`flex flex-col justify-between rounded-xl border p-2.5 text-xs transition ${
                isActive
                  ? 'border-amber-400/60 bg-amber-950/15 ring-1 ring-amber-400/30'
                  : isSolved
                    ? 'border-emerald-500/35 bg-emerald-950/10'
                    : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
              }`}
            >
              <div>
                <div className="mb-1 flex items-center justify-between gap-1">
                  <span className="font-mono text-[10px] text-cyan-300">
                    #{m.number} · {m.gameId.toUpperCase()}
                  </span>
                  {isSolved ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                  ) : (
                    <span className="rounded bg-slate-900 px-1.5 py-0.5 text-[9.5px] text-slate-400">
                      {m.difficulty}
                    </span>
                  )}
                </div>
                <div className="font-semibold text-slate-200">{m.title}</div>
                <div className="mt-0.5 text-[10.5px] text-slate-400">{m.concept}</div>
              </div>
              <button
                onClick={() => {
                  setShowHint(false);
                  onStartMission(m);
                }}
                className={`mt-2 flex w-full items-center justify-center gap-1 rounded-lg py-1 font-mono text-[10.5px] font-semibold transition ${
                  isActive
                    ? 'bg-amber-500/25 text-amber-200'
                    : 'bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25'
                }`}
              >
                <Play className="h-3 w-3" /> {isActive ? 'Neu laden' : 'Mission starten'}
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
};
