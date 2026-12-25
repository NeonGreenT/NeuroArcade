import React, { useState } from 'react';
import Editor from '@monaco-editor/react';
import { Play, RotateCcw, FileCode2, FileJson, AlertTriangle, CheckCircle2 } from 'lucide-react';
import { AIBlueprintFiles } from '../ai/types';
import { makeLocalizedSensorsJs } from '../games/codeTemplates';
import { Lang } from '../i18n';

export type CodeTabKey = 'architecture.json' | 'reward.js' | 'agent.js' | 'sensors.js';

interface CodeWorkbenchProps {
  files: AIBlueprintFiles;
  gameName?: string;
  inputLabels?: string[];
  lang?: Lang;
  activeTab: CodeTabKey;
  onSelectTab: (tab: CodeTabKey) => void;
  onChangeFiles: (files: AIBlueprintFiles) => void;
  onApplyCode: () => void;
  onResetDefault: () => void;
  error: string | null;
  statusMsg: string | null;
  dirty: boolean;
  beginnerMode?: boolean;
}

export const CodeWorkbench: React.FC<CodeWorkbenchProps> = ({
  files,
  gameName = 'Spiel',
  inputLabels = [],
  lang = 'de',
  activeTab,
  onSelectTab,
  onChangeFiles,
  onApplyCode,
  onResetDefault,
  error,
  statusMsg,
  dirty,
  beginnerMode = false,
}) => {
  const [copied, setCopied] = useState(false);

  const currentCode =
    activeTab === 'architecture.json'
      ? files.architectureJson
      : activeTab === 'reward.js'
        ? files.rewardCode
        : activeTab === 'sensors.js'
          ? (files.sensorsCode ?? makeLocalizedSensorsJs(gameName, inputLabels, lang))
          : files.agentCode;

  const currentLang = activeTab === 'architecture.json' ? 'json' : 'javascript';

  const handleEditorChange = (val: string | undefined) => {
    const next = val ?? '';
    if (activeTab === 'architecture.json') {
      onChangeFiles({ ...files, architectureJson: next });
    } else if (activeTab === 'reward.js') {
      onChangeFiles({ ...files, rewardCode: next });
    } else if (activeTab === 'sensors.js') {
      onChangeFiles({ ...files, sensorsCode: next });
    } else {
      onChangeFiles({ ...files, agentCode: next });
    }
  };

  const allTabs: { key: CodeTabKey; label: string; hint: string }[] = [
    { key: 'reward.js', label: 'reward.js', hint: 'Belohnungsfunktion' },
    { key: 'architecture.json', label: 'architecture.json', hint: 'Layer & Hyperparameter' },
    { key: 'sensors.js', label: 'sensors.js', hint: 'Eigene Sensor-Transformation (Pro)' },
    { key: 'agent.js', label: 'agent.js', hint: 'Policy / Aktionswahl (Pro)' },
  ];
  const tabs = beginnerMode
    ? allTabs.filter((t) => t.key !== 'agent.js' && t.key !== 'sensors.js')
    : allTabs;

  return (
    <div className="flex h-full flex-col overflow-hidden rounded-xl border border-slate-800/80 bg-[#080d1a]">
      {/* 3-File Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-950/70 px-2.5 py-2">
        <div className="flex items-center gap-1">
          {tabs.map((t) => {
            const active = t.key === activeTab;
            return (
              <button
                key={t.key}
                onClick={() => onSelectTab(t.key)}
                title={t.hint}
                className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 font-mono text-xs transition ${
                  active
                    ? 'bg-cyan-500/15 text-cyan-300 ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                }`}
              >
                {t.key.endsWith('.json') ? (
                  <FileJson className="h-3.5 w-3.5 text-amber-400" />
                ) : (
                  <FileCode2 className="h-3.5 w-3.5 text-cyan-400" />
                )}
                {t.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            onClick={onResetDefault}
            title="Starter-Blueprint wiederherstellen"
            className="flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900 px-2 py-1 text-xs text-slate-300 hover:border-slate-600 hover:text-white"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Reset
          </button>
          <button
            onClick={() => {
              onApplyCode();
              setCopied(true);
              setTimeout(() => setCopied(false), 1200);
            }}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-semibold transition ${
              dirty
                ? 'bg-emerald-500 text-slate-950 shadow-lg shadow-emerald-500/25 hover:bg-emerald-400'
                : 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40 hover:bg-cyan-500/30'
            }`}
          >
            <Play className="h-3.5 w-3.5" />
            {dirty ? 'Code live anwenden' : copied ? 'Angewendet ✓' : 'Anwenden'}
          </button>
        </div>
      </div>

      {/* Status / Error Banner */}
      {error && (
        <div className="flex items-start gap-2 border-b border-rose-500/30 bg-rose-950/50 px-3 py-2 text-xs text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span className="font-mono">{error}</span>
        </div>
      )}
      {!error && statusMsg && (
        <div className="flex items-center gap-2 border-b border-emerald-500/25 bg-emerald-950/30 px-3 py-1.5 text-xs text-emerald-300">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
          <span>{statusMsg}</span>
        </div>
      )}

      {/* Monaco Editor */}
      <div className="min-h-[340px] flex-1">
        <Editor
          height="100%"
          language={currentLang}
          theme="vs-dark"
          value={currentCode}
          onChange={handleEditorChange}
          options={{
            minimap: { enabled: false },
            fontSize: 12.5,
            fontFamily: 'JetBrains Mono, monospace',
            lineNumbersMinChars: 3,
            scrollBeyondLastLine: false,
            smoothScrolling: true,
            tabSize: 2,
            automaticLayout: true,
            padding: { top: 10 },
          }}
        />
      </div>
    </div>
  );
};
