import React from 'react';
import { CheckCircle2, Lock, Play, Compass, Sparkles, Unlock } from 'lucide-react';
import { DEBUG_MISSIONS, DebugMission } from '../games/missions';
import { Lang, TRANSLATIONS } from '../i18n';

interface CampaignViewProps {
  solvedMissionIds: string[];
  completedStages: string[];
  lang?: Lang;
  onCompleteStage: (stageId: string) => void;
  onOpenNeuronDemo: () => void;
  onStartMission: (m: DebugMission) => void;
  onOpenDataLab: () => void;
}

interface StageDef {
  id: string;
  number: number;
  tag: string;
  title: string;
  concept: string;
  desc: string;
  actionLabel: string;
  isDone: boolean;
  onLaunch: () => void;
}

export const CampaignView: React.FC<CampaignViewProps> = ({
  solvedMissionIds,
  completedStages,
  lang = 'de',
  onCompleteStage,
  onOpenNeuronDemo,
  onStartMission,
  onOpenDataLab,
}) => {
  const t = TRANSLATIONS[lang];
  const isEn = lang === 'en';
  const m1 = DEBUG_MISSIONS[0];
  const m2 = DEBUG_MISSIONS[1];
  const m3 = DEBUG_MISSIONS[2];
  const m4 = DEBUG_MISSIONS[3];

  const stages: StageDef[] = [
    {
      id: 'stage-neuron',
      number: 1,
      tag: isEn ? 'BASICS · 2 MIN' : 'GRUNDLAGEN · 2 MIN',
      title: isEn ? 'How Does a Single Neuron Think?' : 'Wie denkt ein einzelnes Neuron?',
      concept: isEn ? 'Weights, Bias & Activation' : 'Gewichte, Bias & Aktivierung',
      desc: isEn
        ? 'Drag 2 sensors, weights, and bias in the interactive mini-demo and watch a single neuron make decisions live.'
        : 'Schiebe in der interaktiven Mini-Demo an 2 Sensoren, Gewichten und Bias und erlebe live, wie ein einzelnes Neuron Entscheidungen trifft.',
      actionLabel: isEn ? '🧪 Start Neuron Demo' : '🧪 Neuron-Demo starten',
      isDone: completedStages.includes('stage-neuron'),
      onLaunch: () => {
        onCompleteStage('stage-neuron');
        onOpenNeuronDemo();
      },
    },
    {
      id: m1.id,
      number: 2,
      tag: isEn ? 'SNAKE · EASY' : 'SNAKE · LEICHT',
      title: isEn ? 'The Cowardly Circler' : m1.title,
      concept: 'Reward Hacking',
      desc: isEn
        ? 'The snake only spins in safe circles instead of eating apples because survival reward beats food. Fix reward.js and reach Score ≥ 8!'
        : `${m1.symptom} — ${m1.goalText}`,
      actionLabel: isEn ? '▶ Start Mission' : '▶ Mission starten',
      isDone: solvedMissionIds.includes(m1.id),
      onLaunch: () => onStartMission(m1),
    },
    {
      id: m2.id,
      number: 3,
      tag: isEn ? 'PONG · EASY' : 'PONG · LEICHT',
      title: isEn ? 'The Blind Goalkeeper' : m2.title,
      concept: isEn ? 'Feature Engineering & Sensors' : m2.concept,
      desc: isEn
        ? 'The paddle always reacts too late because the Ball VY velocity sensor is masked off. Re-enable it in the Sensor Inspector and reach Score ≥ 6!'
        : `${m2.symptom} — ${m2.goalText}`,
      actionLabel: isEn ? '▶ Start Mission' : '▶ Mission starten',
      isDone: solvedMissionIds.includes(m2.id),
      onLaunch: () => onStartMission(m2),
    },
    {
      id: m3.id,
      number: 4,
      tag: isEn ? 'SNAKE · MEDIUM' : 'SNAKE · MITTEL',
      title: isEn ? 'Genetic Inbreeding & Plateau' : m3.title,
      concept: isEn ? 'Exploration, Mutation & Generalization' : m3.concept,
      desc: isEn
        ? 'All agents are nearly identical clones stuck on a low plateau. Raise mutation or enable Auto-Tune to break past Score ≥ 12!'
        : `${m3.symptom} — ${m3.goalText}`,
      actionLabel: isEn ? '▶ Start Mission' : '▶ Mission starten',
      isDone: solvedMissionIds.includes(m3.id),
      onLaunch: () => onStartMission(m3),
    },
    {
      id: m4.id,
      number: 5,
      tag: isEn ? 'PONG · ADVANCED' : 'PONG · FORTGESCHRITTEN',
      title: isEn ? 'DQN Gradient Explosion' : m4.title,
      concept: isEn ? 'Deep RL Stability & Reward Scale' : m4.concept,
      desc: isEn
        ? 'Huge rewards (+1000) and an extreme learning rate destabilize Deep Q-Learning. Tame both and reach Score ≥ 5!'
        : `${m4.symptom} — ${m4.goalText}`,
      actionLabel: isEn ? '▶ Start Mission' : '▶ Mission starten',
      isDone: solvedMissionIds.includes(m4.id),
      onLaunch: () => onStartMission(m4),
    },
    {
      id: 'stage-datalab',
      number: 6,
      tag: isEn ? 'FINALE · REAL WORLD' : 'FINALE · ECHTE WELT',
      title: isEn ? 'From Games to Real Data (CSV AI)' : 'Vom Spiel zu echten Daten (CSV-KI)',
      concept: isEn ? 'Supervised Learning & Transfer' : 'Supervised Learning & Transfer',
      desc: isEn
        ? 'Apply your AI skills outside games: train a real neural network on tabular CSV data in the Data Lab and test live predictions!'
        : 'Wende dein Wissen außerhalb von Spielen an: Trainiere im Daten-Lab eine echte KI auf Maschinendaten (CSV) und teste eigene Vorhersagen!',
      actionLabel: isEn ? '📊 Launch Data Lab' : '📊 Daten-Lab starten',
      isDone: completedStages.includes('stage-datalab'),
      onLaunch: () => onOpenDataLab(),
    },
  ];

  const doneCount = stages.filter((s) => s.isDone).length;
  const pct = Math.round((doneCount / stages.length) * 100);
  const firstOpenIdx = stages.findIndex((s) => !s.isDone);
  const currentIdx = firstOpenIdx === -1 ? stages.length - 1 : firstOpenIdx;

  return (
    <main className="mx-auto max-w-[1320px] space-y-5 p-4">
      {/* Campaign Progress Header */}
      <div className="rounded-2xl border border-amber-500/30 bg-gradient-to-r from-amber-950/35 via-slate-900/95 to-emerald-950/25 p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-amber-300">
              <Compass className="h-4 w-4" />{' '}
              {isEn
                ? 'AI Campaign · 6 Stages from 0 to AI Builder'
                : 'KI-Kampagne · 6 Stufen von 0 zum KI-Ersteller'}
            </div>
            <h2 className="mt-1 text-lg font-bold text-white">{t.campaignHeading}</h2>
            <p className="mt-1 max-w-2xl text-xs text-slate-300">{t.campaignSub}</p>
          </div>
          <div className="min-w-[180px] rounded-xl border border-slate-800 bg-slate-950/80 p-3">
            <div className="mb-1 flex items-center justify-between font-mono text-xs">
              <span className="text-slate-400">{t.progressLabel}</span>
              <span className="font-bold text-emerald-300">
                {doneCount} / {stages.length} ({pct}%)
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full bg-gradient-to-r from-amber-400 to-emerald-400 transition-all"
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* 6 Campaign Stages Grid (unlocked vs locked/grayed-out!) */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
        {stages.map((st, idx) => {
          const isUnlocked = st.isDone || idx <= currentIdx;
          const isCurrent = !st.isDone && idx === currentIdx;
          return (
            <div
              key={st.id}
              className={`relative flex flex-col justify-between rounded-2xl border p-4 transition ${
                st.isDone
                  ? 'border-emerald-500/40 bg-emerald-950/15'
                  : isCurrent
                    ? 'border-amber-400/60 bg-gradient-to-b from-amber-950/25 to-[#080d1a] shadow-lg shadow-amber-950/30 ring-1 ring-amber-400/30'
                    : 'border-slate-800/70 bg-slate-950/45 opacity-55 grayscale-[35%] hover:opacity-80'
              }`}
            >
              <div>
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span
                    className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-bold ${
                      st.isDone
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : isCurrent
                          ? 'bg-amber-500/20 text-amber-300'
                          : 'bg-slate-900 text-slate-500'
                    }`}
                  >
                    {isEn ? 'STAGE' : 'STUFE'} {st.number} · {st.tag}
                  </span>
                  {st.isDone ? (
                    <span className="flex items-center gap-1 font-mono text-[10.5px] font-bold text-emerald-400">
                      <CheckCircle2 className="h-4 w-4" /> {isEn ? 'Solved' : 'Gelöst'}
                    </span>
                  ) : isCurrent ? (
                    <span className="flex items-center gap-1 font-mono text-[10.5px] font-semibold text-amber-300">
                      <Sparkles className="h-3.5 w-3.5" /> {isEn ? 'Next Step' : 'Nächster Schritt'}
                    </span>
                  ) : (
                    <span className="flex items-center gap-1 font-mono text-[10.5px] text-slate-500">
                      <Lock className="h-3.5 w-3.5" /> {isEn ? 'Locked' : 'Gesperrt'}
                    </span>
                  )}
                </div>

                <h3 className={`text-sm font-bold ${isUnlocked ? 'text-white' : 'text-slate-400'}`}>
                  {st.title}
                </h3>
                <div className="mt-0.5 font-mono text-[11px] text-cyan-400/90">{st.concept}</div>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">{st.desc}</p>
              </div>

              <div className="mt-4 flex items-center justify-between gap-2 pt-2">
                {isUnlocked ? (
                  <button
                    onClick={st.onLaunch}
                    className={`flex w-full items-center justify-center gap-1.5 rounded-xl py-2 text-xs font-bold transition ${
                      isCurrent
                        ? 'bg-gradient-to-r from-amber-400 to-emerald-400 text-slate-950 shadow hover:from-amber-300 hover:to-emerald-300'
                        : 'border border-emerald-500/35 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25'
                    }`}
                  >
                    <Play className="h-3.5 w-3.5" />
                    {st.isDone ? (isEn ? 'Play Again' : 'Nochmal spielen') : st.actionLabel}
                  </button>
                ) : (
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="text-[11px] text-slate-500">
                      {isEn
                        ? `Complete Stage ${st.number - 1} first`
                        : `Löse zuerst Stufe ${st.number - 1}`}
                    </span>
                    <button
                      onClick={st.onLaunch}
                      title={
                        isEn
                          ? 'Skip lock and open stage directly'
                          : 'Für Erfahrene: Stufe trotzdem direkt öffnen'
                      }
                      className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900/80 px-2 py-1 text-[10.5px] text-slate-400 hover:border-slate-700 hover:text-slate-200"
                    >
                      <Unlock className="h-3 w-3" /> {isEn ? 'Unlock anyway' : 'Trotzdem öffnen'}
                    </button>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </main>
  );
};
