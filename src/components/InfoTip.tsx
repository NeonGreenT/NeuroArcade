import React, { useState } from 'react';
import { HelpCircle } from 'lucide-react';

interface InfoTipProps {
  title: string;
  body: string;
  tip?: string;
  align?: 'left' | 'right' | 'center';
  children?: React.ReactNode;
}

export const InfoTip: React.FC<InfoTipProps> = ({
  title,
  body,
  tip,
  align = 'center',
  children,
}) => {
  const [open, setOpen] = useState(false);

  const posClass =
    align === 'left'
      ? 'left-0'
      : align === 'right'
        ? 'right-0'
        : 'left-1/2 -translate-x-1/2';

  return (
    <span
      className="relative inline-flex items-center"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      {children ?? (
        <HelpCircle className="h-3.5 w-3.5 cursor-help text-slate-500 transition hover:text-cyan-400" />
      )}
      {open && (
        <div
          className={`pointer-events-none absolute bottom-full z-50 mb-2 w-64 rounded-xl border border-cyan-500/35 bg-[#070d1c]/95 p-3 text-left shadow-2xl shadow-cyan-950/60 backdrop-blur-md ${posClass}`}
        >
          <div className="mb-1 font-mono text-[11px] font-semibold text-cyan-300">{title}</div>
          <p className="text-[11px] leading-relaxed text-slate-300">{body}</p>
          {tip && (
            <div className="mt-1.5 rounded-lg bg-emerald-500/10 px-2 py-1 text-[10.5px] leading-snug text-emerald-300">
              <strong className="font-semibold">Tipp:</strong> {tip}
            </div>
          )}
        </div>
      )}
    </span>
  );
};
