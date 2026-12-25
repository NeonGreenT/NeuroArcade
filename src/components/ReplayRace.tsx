import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Play, Pause, RotateCcw, Flag, Sparkles } from 'lucide-react';
import { GameEnvironment, GameMeta, RecordedReplay } from '../ai/types';

interface ReplayRaceProps {
  game: GameMeta;
  replays: RecordedReplay[];
}

export const ReplayRace: React.FC<ReplayRaceProps> = ({ game, replays }) => {
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [playing, setPlaying] = useState(true);
  const [frame, setFrame] = useState(0);
  const [speed, setSpeed] = useState(2);

  const canvasRefs = useRef<(HTMLCanvasElement | null)[]>([]);
  const envsRef = useRef<GameEnvironment[]>([]);
  const frameRef = useRef(0);

  // Auto-select up to 4 representative milestones (first, middle, latest, best)
  useEffect(() => {
    if (replays.length === 0) {
      setSelectedIds([]);
      return;
    }
    setSelectedIds((prev) => {
      const valid = prev.filter((id) => replays.some((r) => r.id === id));
      if (valid.length > 0) return valid;
      const picks: RecordedReplay[] = [];
      picks.push(replays[0]);
      if (replays.length >= 3) picks.push(replays[Math.floor(replays.length / 2)]);
      const best = [...replays].sort((a, b) => b.fitness - a.fitness)[0];
      if (best && !picks.some((p) => p.id === best.id)) picks.push(best);
      const last = replays[replays.length - 1];
      if (last && !picks.some((p) => p.id === last.id)) picks.push(last);
      return picks.slice(0, 4).map((p) => p.id);
    });
  }, [replays]);

  const selectedKey = selectedIds.join(',');
  const activeReplays = useMemo(
    () => replays.filter((r) => selectedIds.includes(r.id)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [replays, selectedKey]
  );
  const maxFrames = Math.max(1, ...activeReplays.map((r) => r.actions.length));

  // Reset environments whenever selection changes
  useEffect(() => {
    envsRef.current = activeReplays.map((r) => {
      const env = game.createEnv();
      env.reset(r.seed, null);
      return env;
    });
    frameRef.current = 0;
    setFrame(0);
  }, [game, activeReplays]);

  // Step & render loop (never mutates envsRef inside React state updater!)
  useEffect(() => {
    let rafId = 0;
    let accum = 0;
    let lastTime = performance.now();

    const drawAll = () => {
      activeReplays.forEach((_, idx) => {
        const canvas = canvasRefs.current[idx];
        const env = envsRef.current[idx];
        if (!canvas || !env) return;
        const ctx = canvas.getContext('2d');
        if (ctx) env.render(ctx, canvas.width, canvas.height, false);
      });
    };

    const loop = (now: number) => {
      const dt = Math.min(50, now - lastTime);
      lastTime = now;

      if (playing && activeReplays.length > 0) {
        accum += (dt / 1000) * 18 * speed;
        const stepsToRun = Math.floor(accum);
        if (stepsToRun > 0) {
          accum -= stepsToRun;
          let nextF = frameRef.current;
          for (let s = 0; s < stepsToRun; s++) {
            if (nextF >= maxFrames) {
              envsRef.current.forEach((env, idx) => env.reset(activeReplays[idx].seed, null));
              nextF = 0;
            } else {
              envsRef.current.forEach((env, idx) => {
                const act = activeReplays[idx].actions[nextF];
                if (act !== undefined && !env.isDone()) {
                  env.step(act);
                }
              });
              nextF++;
            }
          }
          frameRef.current = nextF;
          setFrame(nextF);
        }
      }

      drawAll();
      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [playing, speed, activeReplays, maxFrames]);

  const seekTo = (targetFrame: number) => {
    envsRef.current.forEach((env, idx) => {
      const rep = activeReplays[idx];
      env.reset(rep.seed, null);
      for (let f = 0; f < targetFrame && f < rep.actions.length; f++) {
        if (!env.isDone()) env.step(rep.actions[f]);
      }
    });
    frameRef.current = targetFrame;
    setFrame(targetFrame);
  };

  const toggleReplay = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 4) return [...prev.slice(1), id];
      return [...prev, id];
    });
  };

  if (replays.length === 0) {
    return (
      <div className="flex h-[420px] flex-col items-center justify-center gap-3 rounded-2xl border border-slate-800/80 bg-[#080d1a] p-6 text-center">
        <Flag className="h-10 w-10 text-cyan-400/50" />
        <div className="text-sm font-medium text-slate-200">
          Noch keine Meilenstein-Replays aufgenommen
        </div>
        <p className="max-w-md text-xs text-slate-400">
          Starte kurz das Training im Parallel- oder Single-Modus. Sobald die erste Generation/Episode
          abgeschlossen ist, werden automatisch Meilensteine gespeichert, die du hier{' '}
          <strong className="text-cyan-300">parallel gegeneinander</strong> abspielen kannst!
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3 rounded-2xl border border-slate-800/80 bg-[#080d1a] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-400">
          <Sparkles className="h-4 w-4" />
          Replay-Race: Sequenzielle Generationen parallel vergleichen (max. 4)
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setPlaying((p) => !p)}
            className="flex items-center gap-1 rounded-lg bg-cyan-500/20 px-2.5 py-1 text-xs font-medium text-cyan-300 ring-1 ring-cyan-500/40 hover:bg-cyan-500/30"
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {playing ? 'Pause' : 'Abspielen'}
          </button>
          <button
            onClick={() => seekTo(0)}
            className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 hover:text-white"
            title="Von vorn starten"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <select
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-xs text-slate-200"
          >
            <option value={1}>1×</option>
            <option value={2}>2×</option>
            <option value={4}>4×</option>
            <option value={8}>8×</option>
          </select>
        </div>
      </div>

      {/* Milestone selector pills */}
      <div className="flex flex-wrap gap-1.5">
        {replays.map((r) => {
          const on = selectedIds.includes(r.id);
          return (
            <button
              key={r.id}
              onClick={() => toggleReplay(r.id)}
              className={`rounded-lg px-2.5 py-1 font-mono text-[11px] transition ${
                on
                  ? 'bg-violet-500/25 text-violet-200 ring-1 ring-violet-400/60'
                  : 'bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
            >
              {r.label} · Score {r.score}
            </button>
          );
        })}
      </div>

      {/* Timeline scrubber */}
      <div className="flex items-center gap-3 text-xs text-slate-400">
        <span className="font-mono text-[11px]">
          Schritt {frame} / {maxFrames}
        </span>
        <input
          type="range"
          min={0}
          max={maxFrames}
          value={Math.min(frame, maxFrames)}
          onChange={(e) => seekTo(Number(e.target.value))}
          className="flex-1 accent-cyan-400"
        />
      </div>

      {/* Parallel playback grid */}
      <div
        className={`grid gap-3 ${
          activeReplays.length <= 1
            ? 'grid-cols-1'
            : activeReplays.length === 2
              ? 'grid-cols-2'
              : 'grid-cols-2'
        }`}
      >
        {activeReplays.map((r, idx) => (
          <div
            key={r.id}
            className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950/80 p-2"
          >
            <div className="mb-1.5 flex items-center justify-between font-mono text-[11px]">
              <span className="font-semibold text-cyan-300">{r.label}</span>
              <span className="text-slate-400">
                End-Score: <strong className="text-emerald-300">{r.score}</strong> · Fit {r.fitness}
              </span>
            </div>
            <canvas
              ref={(el) => {
                canvasRefs.current[idx] = el;
              }}
              width={game.createEnv().width}
              height={game.createEnv().height}
              className="mx-auto max-h-[240px] w-full rounded-lg object-contain"
            />
          </div>
        ))}
      </div>
    </div>
  );
};
