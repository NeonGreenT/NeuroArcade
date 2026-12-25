import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  Upload,
  Sparkles,
  Download,
  Sliders,
  Database,
  Layers,
  CheckCircle2,
} from 'lucide-react';
import { NeuralNetwork } from '../ai/neuralNet';
import { ActivationType, NetworkSnapshot } from '../ai/types';
import { ExportLang, generateStandaloneCode, triggerFileDownload } from '../ai/codeExport';
import { ExternalBridgePanel } from './ExternalBridgePanel';
import { NeuralGraph } from './NeuralGraph';
import { Lang, TRANSLATIONS } from '../i18n';

type SubMode = '2d' | 'csv' | 'bridge';
type Preset2D = 'xor' | 'circle' | 'spiral' | 'linear';

interface Point2D {
  x: number; // -1 .. 1
  y: number; // -1 .. 1
  label: 0 | 1;
}

interface ParsedCSV {
  name: string;
  headers: string[];
  rows: string[][];
}

function make2DDataset(preset: Preset2D): Point2D[] {
  const pts: Point2D[] = [];
  let seed = 42;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const noise = () => (rand() - 0.5) * 0.14;

  if (preset === 'xor') {
    for (let i = 0; i < 160; i++) {
      const x = rand() * 1.8 - 0.9;
      const y = rand() * 1.8 - 0.9;
      if (Math.abs(x) < 0.08 || Math.abs(y) < 0.08) continue;
      const label: 0 | 1 = x * y >= 0 ? 1 : 0;
      pts.push({ x, y, label });
    }
  } else if (preset === 'circle') {
    for (let i = 0; i < 180; i++) {
      const isOuter = i >= 90;
      const r = isOuter ? 0.62 + rand() * 0.28 : rand() * 0.42;
      const ang = rand() * Math.PI * 2;
      pts.push({
        x: Math.cos(ang) * r + noise() * 0.4,
        y: Math.sin(ang) * r + noise() * 0.4,
        label: isOuter ? 1 : 0,
      });
    }
  } else if (preset === 'spiral') {
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < 85; i++) {
        const r = (i / 85) * 0.85 + 0.06;
        const t = (i / 85) * Math.PI * 2.5 + (c === 1 ? Math.PI : 0);
        pts.push({
          x: Math.cos(t) * r + noise() * 0.5,
          y: Math.sin(t) * r + noise() * 0.5,
          label: c as 0 | 1,
        });
      }
    }
  } else {
    for (let i = 0; i < 160; i++) {
      const x = rand() * 1.8 - 0.9;
      const y = rand() * 1.8 - 0.9;
      pts.push({ x, y, label: x + y * 0.7 > 0.05 ? 1 : 0 });
    }
  }
  return pts;
}

function generateSampleCSV(kind: 'housing' | 'plc' | 'churn'): ParsedCSV {
  let seed = kind === 'housing' ? 101 : kind === 'plc' ? 202 : 303;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  if (kind === 'housing') {
    const rows: string[][] = [];
    for (let i = 0; i < 160; i++) {
      const sqm = Math.round(35 + rand() * 145);
      const rooms = Math.max(1, Math.min(7, Math.round(sqm / 28 + (rand() - 0.5))));
      const age = Math.round(rand() * 55);
      const location = Number((1 + rand() * 9).toFixed(1));
      const price = Math.round(
        Math.max(85, sqm * 3.1 + rooms * 18 - age * 1.6 + location * 24 + (rand() - 0.5) * 32)
      );
      rows.push([String(sqm), String(rooms), String(age), String(location), String(price)]);
    }
    return {
      name: 'Immobilienpreise (Beispiel)',
      headers: ['Flaeche_m2', 'Zimmer', 'Alter_Jahre', 'Lage_1bis10', 'Preis_kEUR'],
      rows,
    };
  }

  if (kind === 'plc') {
    const rows: string[][] = [];
    for (let i = 0; i < 180; i++) {
      const temp = Number((42 + rand() * 56).toFixed(1));
      const vib = Number((0.4 + rand() * 7.5).toFixed(2));
      const pressure = Number((3.0 + rand() * 6.5).toFixed(2));
      const hours = Math.round(200 + rand() * 4800);
      const riskScore =
        (temp > 78 ? 1.4 : 0) +
        (vib > 4.6 ? 1.5 : 0) +
        (pressure > 7.8 || pressure < 3.8 ? 0.9 : 0) +
        (hours > 3600 ? 0.8 : 0) +
        (rand() - 0.5) * 0.5;
      const status = riskScore > 1.75 ? 'Ausfall-Risiko' : 'OK';
      rows.push([String(temp), String(vib), String(pressure), String(hours), status]);
    }
    return {
      name: 'SPS / Maschinen-Wartung (Beispiel)',
      headers: ['Temp_C', 'Vibration_mms', 'Druck_bar', 'Laufzeit_h', 'Zustand'],
      rows,
    };
  }

  const rows: string[][] = [];
  for (let i = 0; i < 180; i++) {
    const months = Math.round(1 + rand() * 48);
    const fee = Number((15 + rand() * 85).toFixed(1));
    const tickets = Math.floor(rand() * 8);
    const usage = Number((0.5 + rand() * 22).toFixed(1));
    const churnScore =
      (tickets >= 4 ? 1.4 : 0) +
      (fee > 65 ? 0.9 : 0) +
      (usage < 4 ? 1.2 : 0) +
      (months < 8 ? 0.8 : -0.6) +
      (rand() - 0.5) * 0.5;
    const status = churnScore > 1.35 ? 'Kuendigt' : 'Bleibt';
    rows.push([String(months), String(fee), String(tickets), String(usage), status]);
  }
  return {
    name: 'Kunden-Abwanderung (Beispiel)',
    headers: ['Monate', 'Gebuehr_EUR', 'Support_Tickets', 'Nutzung_h_Woche', 'Status'],
    rows,
  };
}

function parseCSVText(text: string, name: string): ParsedCSV | null {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length < 4) return null;
  const delim = lines[0].split(';').length > lines[0].split(',').length ? ';' : ',';
  const splitLine = (line: string) =>
    line.split(delim).map((c) => c.trim().replace(/^"|"$/g, ''));
  const headers = splitLine(lines[0]);
  if (headers.length < 2) return null;
  const rows = lines
    .slice(1)
    .map(splitLine)
    .filter((r) => r.length === headers.length);
  if (rows.length < 4) return null;
  return { name, headers, rows };
}

interface DataLabProps {
  onCompleteCsvTask?: () => void;
  lang?: Lang;
}

export const DataLab: React.FC<DataLabProps> = ({ onCompleteCsvTask, lang = 'de' }) => {
  const t = TRANSLATIONS[lang];
  const [subMode, setSubMode] = useState<SubMode>('2d');
  const [showQuickGuide, setShowQuickGuide] = useState(true);

  // === 2D SANDBOX STATE ===
  const [preset2D, setPreset2D] = useState<Preset2D>('xor');
  const [points, setPoints] = useState<Point2D[]>(() => make2DDataset('xor'));
  const [paintClass, setPaintClass] = useState<0 | 1>(1);
  const [hidden2D, setHidden2D] = useState<number[]>([8, 6]);
  const [act2D, setAct2D] = useState<ActivationType>('tanh');
  const [lr2D, setLr2D] = useState(0.03);
  const [running2D, setRunning2D] = useState(true);
  const [epoch2D, setEpoch2D] = useState(0);
  const [metrics2D, setMetrics2D] = useState({ loss: 0, acc: 0 });
  const [snap2D, setSnap2D] = useState<NetworkSnapshot | null>(null);
  const net2DRef = useRef<NeuralNetwork | null>(null);
  const canvas2DRef = useRef<HTMLCanvasElement | null>(null);

  // === CSV LAB STATE ===
  const [csv, setCsv] = useState<ParsedCSV>(() => generateSampleCSV('plc'));
  const [targetCol, setTargetCol] = useState<number>(4);
  const [inputCols, setInputCols] = useState<number[]>([0, 1, 2, 3]);
  const [csvHidden, setCsvHidden] = useState<number[]>([12, 8]);
  const [csvAct, setCsvAct] = useState<ActivationType>('tanh');
  const [csvLr, setCsvLr] = useState(0.015);
  const [csvRunning, setCsvRunning] = useState(false);
  const [csvEpoch, setCsvEpoch] = useState(0);
  const [csvMetrics, setCsvMetrics] = useState({
    trainLoss: 0,
    valMetric: 0,
    f1Score: 0,
    confusion: [] as number[][],
    metricLabel: 'Val-Genauigkeit',
    taskType: 'classification' as 'classification' | 'regression',
  });
  const [csvSnap, setCsvSnap] = useState<NetworkSnapshot | null>(null);
  const [csvSaliency, setCsvSaliency] = useState<number[]>([]);
  const [testInputs, setTestInputs] = useState<number[]>([72, 3.2, 5.5, 1800]);
  const [testPredText, setTestPredText] = useState<string>('—');
  const [exportNote, setExportNote] = useState<string | null>(null);
  const csvNetRef = useRef<NeuralNetwork | null>(null);

  // Rebuild 2D Network when architecture changes
  const reset2DNet = () => {
    const sizes = [2, ...hidden2D, 2];
    const acts: ActivationType[] = [...hidden2D.map(() => act2D), 'linear'];
    const net = new NeuralNetwork(sizes, acts);
    net2DRef.current = net;
    setEpoch2D(0);
    setMetrics2D({ loss: 0, acc: 0 });
    net.forward([0.2, -0.3]);
    setSnap2D(net.getSnapshot());
  };

  useEffect(() => {
    reset2DNet();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hidden2D, act2D]);

  // 2D Training & Heatmap Render Loop
  useEffect(() => {
    if (subMode !== '2d') return;
    let raf = 0;
    let lastDraw = 0;

    const renderHeatmap = (net: NeuralNetwork) => {
      const canvas = canvas2DRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const W = canvas.width;
      const H = canvas.height;
      const step = 6;

      for (let py = 0; py < H; py += step) {
        const y = 1 - (py / H) * 2;
        for (let px = 0; px < W; px += step) {
          const x = (px / W) * 2 - 1;
          const out = net.forwardRaw([x, y]);
          const diff = out[1] - out[0];
          const p1 = 1 / (1 + Math.exp(-Math.max(-10, Math.min(10, diff))));
          // Blend Cyan (#0891b2) -> Dark (#0b1224) -> Amber (#d97706)
          const r = Math.round(12 + p1 * 185);
          const g = Math.round(135 - Math.abs(p1 - 0.5) * 35);
          const b = Math.round(185 - p1 * 165);
          ctx.fillStyle = `rgba(${r},${g},${b},0.48)`;
          ctx.fillRect(px, py, step, step);
        }
      }

      // Axes
      ctx.strokeStyle = 'rgba(148,163,184,0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(W / 2, 0);
      ctx.lineTo(W / 2, H);
      ctx.moveTo(0, H / 2);
      ctx.lineTo(W, H / 2);
      ctx.stroke();

      // Data points
      for (const p of points) {
        const cx = ((p.x + 1) / 2) * W;
        const cy = ((1 - p.y) / 2) * H;
        ctx.beginPath();
        ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = p.label === 1 ? '#fbbf24' : '#22d3ee';
        ctx.fill();
        ctx.strokeStyle = '#020617';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    };

    const tick = (now: number) => {
      const net = net2DRef.current;
      if (net && points.length >= 2) {
        if (running2D) {
          const xs = points.map((p) => [p.x, p.y]);
          const ys = points.map((p) => p.label);
          let loss = 0;
          for (let k = 0; k < 4; k++) {
            loss = net.trainSupervisedBatch(xs, ys, lr2D).loss;
          }
          let correct = 0;
          for (let i = 0; i < points.length; i++) {
            const out = net.forwardRaw(xs[i]);
            const pred = out[1] > out[0] ? 1 : 0;
            if (pred === ys[i]) correct++;
          }
          setEpoch2D((e) => e + 4);
          setMetrics2D({ loss, acc: Math.round((correct / points.length) * 100) });
        }

        if (now - lastDraw > 55) {
          lastDraw = now;
          renderHeatmap(net);
          net.forward([points[0].x, points[0].y]);
          setSnap2D(net.getSnapshot());
        }
      }
      raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [subMode, points, running2D, lr2D]);

  // === CSV DATA PREPARATION (Strict Anti-Leakage Train-Only Z-Score + Auto One-Hot + Imputation!) ===
  const csvPrepared = useMemo(() => {
    const validIn = inputCols.filter((c) => c !== targetCol && c < csv.headers.length);
    if (validIn.length === 0 || targetCol >= csv.headers.length) return null;

    // Detect classification vs regression on target column
    const rawTargets = csv.rows.map((r) => (r[targetCol] ?? '').trim()).filter((v) => v.length > 0);
    const numericTargets = rawTargets.map((v) => Number(v.replace(',', '.')));
    const allNumeric = numericTargets.length > 0 && numericTargets.every((n) => Number.isFinite(n));
    const uniqueStr = Array.from(new Set(rawTargets));
    const isClassification = !allNumeric || uniqueStr.length <= 6;

    // Deterministic seeded shuffle BEFORE 80/20 split to prevent order bias
    const indexedRows = csv.rows.map((r, i) => ({ r, i }));
    let shufSeed = 1337;
    const shufRand = () => {
      shufSeed = (shufSeed * 1664525 + 1013904223) >>> 0;
      return shufSeed / 4294967296;
    };
    for (let i = indexedRows.length - 1; i > 0; i--) {
      const j = Math.floor(shufRand() * (i + 1));
      const tmp = indexedRows[i];
      indexedRows[i] = indexedRows[j];
      indexedRows[j] = tmp;
    }

    // Filter rows with valid target
    const cleanRows = indexedRows
      .map((x) => x.r)
      .filter((row) => {
        const tv = (row[targetCol] ?? '').trim();
        if (!tv) return false;
        if (isClassification) return uniqueStr.includes(tv);
        return Number.isFinite(Number(tv.replace(',', '.')));
      });

    if (cleanRows.length < 6) return null;

    // 1. STRICT 80/20 SPLIT FIRST (Anti-Data-Leakage!)
    const split = Math.max(4, Math.floor(cleanRows.length * 0.8));
    const trainRows = cleanRows.slice(0, split);
    const valRows = cleanRows.slice(split);

    // 2. Detect numeric vs categorical input columns on TRAIN split ONLY (Auto One-Hot + Mean Imputation)
    type ColSpec =
      | { kind: 'num'; colIdx: number; label: string; imputeMean: number }
      | { kind: 'cat'; colIdx: number; label: string; categories: string[] };

    const colSpecs: ColSpec[] = [];
    for (const c of validIn) {
      const vals = trainRows.map((r) => (r[c] ?? '').trim());
      const nums = vals.map((v) => (v === '' ? NaN : Number(v.replace(',', '.'))));
      const validNums = nums.filter((n) => Number.isFinite(n));
      if (validNums.length >= vals.length * 0.6) {
        const imputeMean = validNums.length
          ? validNums.reduce((a, b) => a + b, 0) / validNums.length
          : 0;
        colSpecs.push({ kind: 'num', colIdx: c, label: csv.headers[c], imputeMean });
      } else {
        // Categorical column -> automatic One-Hot Encoding (up to 8 top categories)
        const cats = Array.from(new Set(vals.filter((v) => v.length > 0))).slice(0, 8);
        if (cats.length > 0) {
          colSpecs.push({ kind: 'cat', colIdx: c, label: csv.headers[c], categories: cats });
        }
      }
    }

    const inputLabels: string[] = [];
    for (const spec of colSpecs) {
      if (spec.kind === 'num') inputLabels.push(spec.label);
      else for (const cat of spec.categories) inputLabels.push(`${spec.label}=${cat}`);
    }
    if (inputLabels.length === 0) return null;

    const encodeRow = (row: string[]): number[] => {
      const feats: number[] = [];
      for (const spec of colSpecs) {
        const raw = (row[spec.colIdx] ?? '').trim();
        if (spec.kind === 'num') {
          const n = raw === '' ? NaN : Number(raw.replace(',', '.'));
          feats.push(Number.isFinite(n) ? n : spec.imputeMean);
        } else {
          for (const cat of spec.categories) feats.push(raw === cat ? 1 : 0);
        }
      }
      return feats;
    };

    const trainXRaw = trainRows.map(encodeRow);
    const valXRaw = valRows.map(encodeRow);

    // 3. Fit Z-score normalization STRICTLY on trainXRaw (Zero Data Leakage!)
    const d = inputLabels.length;
    const means = new Array<number>(d).fill(0);
    const stds = new Array<number>(d).fill(1);
    for (let j = 0; j < d; j++) {
      let s = 0;
      for (let i = 0; i < trainXRaw.length; i++) s += trainXRaw[i][j];
      means[j] = s / trainXRaw.length;
      let v = 0;
      for (let i = 0; i < trainXRaw.length; i++) {
        const diff = trainXRaw[i][j] - means[j];
        v += diff * diff;
      }
      stds[j] = Math.sqrt(v / trainXRaw.length) || 1;
    }

    const normRow = (row: number[]) => row.map((v, j) => (v - means[j]) / stds[j]);
    const trainX = trainXRaw.map(normRow);
    const valX = valXRaw.map(normRow);

    const trainYClass = isClassification
      ? trainRows.map((r) => uniqueStr.indexOf((r[targetCol] ?? '').trim()))
      : [];
    const valYClass = isClassification
      ? valRows.map((r) => uniqueStr.indexOf((r[targetCol] ?? '').trim()))
      : [];

    let targetMean = 0;
    let targetStd = 1;
    let trainYReg: number[] = [];
    let valYReg: number[] = [];
    let valYRegRaw: number[] = [];
    if (!isClassification) {
      const trainYRaw = trainRows.map((r) => Number((r[targetCol] ?? '0').replace(',', '.')));
      valYRegRaw = valRows.map((r) => Number((r[targetCol] ?? '0').replace(',', '.')));
      targetMean = trainYRaw.reduce((a, b) => a + b, 0) / trainYRaw.length;
      const v = trainYRaw.reduce((a, b) => a + (b - targetMean) ** 2, 0) / trainYRaw.length;
      targetStd = Math.sqrt(v) || 1;
      trainYReg = trainYRaw.map((y) => (y - targetMean) / targetStd);
      valYReg = valYRegRaw.map((y) => (y - targetMean) / targetStd);
    }

    return {
      isClassification,
      inputLabels,
      outputLabels: isClassification ? uniqueStr : [csv.headers[targetCol]],
      means,
      stds,
      targetMean,
      targetStd,
      trainX,
      valX,
      trainYClass,
      valYClass,
      trainYReg,
      valYReg,
      valYRegRaw,
      totalRows: cleanRows.length,
      oneHotCount: colSpecs.filter((s) => s.kind === 'cat').length,
    };
  }, [csv, inputCols, targetCol]);

  // Reset CSV network when dataset or architecture changes
  const resetCsvNet = () => {
    if (!csvPrepared) return;
    const inSz = csvPrepared.inputLabels.length;
    const outSz = csvPrepared.isClassification ? csvPrepared.outputLabels.length : 1;
    const sizes = [inSz, ...csvHidden, outSz];
    const acts: ActivationType[] = [...csvHidden.map(() => csvAct), 'linear'];
    const net = new NeuralNetwork(sizes, acts);
    csvNetRef.current = net;
    setCsvEpoch(0);
    setCsvSaliency(new Array(inSz).fill(0));
    setTestInputs(csvPrepared.means.map((m) => Number(m.toFixed(2))));
    net.forward(csvPrepared.trainX[0]);
    setCsvSnap(net.getSnapshot());
    setCsvMetrics({
      trainLoss: 0,
      valMetric: 0,
      f1Score: 0,
      confusion: [],
      metricLabel: csvPrepared.isClassification ? 'Val-Genauigkeit' : 'Ø Fehler (MAE)',
      taskType: csvPrepared.isClassification ? 'classification' : 'regression',
    });
  };

  useEffect(() => {
    resetCsvNet();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [csvPrepared, csvHidden, csvAct]);

  // Live CSV Training Loop
  useEffect(() => {
    if (subMode !== 'csv' || !csvRunning || !csvPrepared) return;
    let raf = 0;

    const step = () => {
      const net = csvNetRef.current;
      if (net && csvPrepared) {
        let loss = 0;
        if (csvPrepared.isClassification) {
          for (let k = 0; k < 5; k++) {
            loss = net.trainSupervisedBatch(csvPrepared.trainX, csvPrepared.trainYClass, csvLr).loss;
          }
          let ok = 0;
          const nCls = csvPrepared.outputLabels.length;
          const cm: number[][] = Array.from({ length: nCls }, () => Array(nCls).fill(0));
          for (let i = 0; i < csvPrepared.valX.length; i++) {
            const out = net.forwardRaw(csvPrepared.valX[i]);
            let best = 0;
            for (let j = 1; j < out.length; j++) if (out[j] > out[best]) best = j;
            const actual = csvPrepared.valYClass[i];
            if (actual >= 0 && actual < nCls && best < nCls) cm[actual][best]++;
            if (best === actual) ok++;
          }
          // Macro F1-Score across classes (exposes class imbalance!)
          let f1Sum = 0;
          let activeCls = 0;
          for (let c = 0; c < nCls; c++) {
            const tp = cm[c][c];
            let fp = 0;
            let fn = 0;
            for (let k = 0; k < nCls; k++) {
              if (k !== c) {
                fp += cm[k][c];
                fn += cm[c][k];
              }
            }
            if (tp + fp + fn > 0) {
              f1Sum += (2 * tp) / Math.max(1, 2 * tp + fp + fn);
              activeCls++;
            }
          }
          const f1Pct = activeCls > 0 ? Math.round((f1Sum / activeCls) * 100) : 0;
          const acc = csvPrepared.valX.length
            ? Math.round((ok / csvPrepared.valX.length) * 100)
            : 0;
          setCsvMetrics({
            trainLoss: Number(loss.toFixed(4)),
            valMetric: acc,
            f1Score: f1Pct,
            confusion: cm,
            metricLabel: 'Val-Genauigkeit (%)',
            taskType: 'classification',
          });
        } else {
          const zeroActions = new Array<number>(csvPrepared.trainX.length).fill(0);
          for (let k = 0; k < 5; k++) {
            loss = net.trainDQNBatch(csvPrepared.trainX, zeroActions, csvPrepared.trainYReg, csvLr);
          }
          let absErr = 0;
          for (let i = 0; i < csvPrepared.valX.length; i++) {
            const predNorm = net.forwardRaw(csvPrepared.valX[i])[0];
            const predReal = predNorm * csvPrepared.targetStd + csvPrepared.targetMean;
            absErr += Math.abs(predReal - csvPrepared.valYRegRaw[i]);
          }
          const mae = csvPrepared.valX.length ? absErr / csvPrepared.valX.length : 0;
          setCsvMetrics({
            trainLoss: Number(loss.toFixed(4)),
            valMetric: Number(mae.toFixed(1)),
            f1Score: 0,
            confusion: [],
            metricLabel: `Ø Fehler (${csvPrepared.outputLabels[0]})`,
            taskType: 'regression',
          });
        }

        // Compute average absolute Input Saliency on sample validation rows
        const salAcc = new Array<number>(csvPrepared.inputLabels.length).fill(0);
        const sampleN = Math.min(12, csvPrepared.valX.length);
        for (let i = 0; i < sampleN; i++) {
          const s = net.computeInputSaliency(csvPrepared.valX[i], 0);
          for (let j = 0; j < salAcc.length; j++) salAcc[j] += Math.abs(s[j] ?? 0);
        }
        const maxS = Math.max(1e-6, ...salAcc);
        setCsvSaliency(salAcc.map((v) => v / maxS));
        setCsvEpoch((e) => {
          const next = e + 5;
          if (next >= 25 && onCompleteCsvTask) onCompleteCsvTask();
          return next;
        });
        net.forward(csvPrepared.trainX[0]);
        setCsvSnap(net.getSnapshot());
      }
      raf = requestAnimationFrame(step);
    };

    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [subMode, csvRunning, csvPrepared, csvLr]);

  // Live prediction whenever testInputs or csvEpoch change
  useEffect(() => {
    const net = csvNetRef.current;
    if (!net || !csvPrepared || testInputs.length !== csvPrepared.inputLabels.length) return;
    const norm = testInputs.map((v, j) => (v - csvPrepared.means[j]) / (csvPrepared.stds[j] || 1));
    const out = net.forwardRaw(norm);
    if (csvPrepared.isClassification) {
      let best = 0;
      let maxL = -Infinity;
      for (const v of out) if (v > maxL) maxL = v;
      const exps = out.map((v) => Math.exp(v - maxL));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i;
      const conf = Math.round((exps[best] / sum) * 100);
      setTestPredText(`${csvPrepared.outputLabels[best]} (${conf}% sicher)`);
    } else {
      const val = out[0] * csvPrepared.targetStd + csvPrepared.targetMean;
      setTestPredText(`${val.toFixed(1)} (${csvPrepared.outputLabels[0]})`);
    }
  }, [testInputs, csvEpoch, csvPrepared]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const y = 1 - ((e.clientY - rect.top) / rect.height) * 2;
    setPoints((prev) => [...prev, { x, y, label: paintClass }]);
  };

  const handleCsvUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const parsed = parseCSVText(String(reader.result ?? ''), file.name);
      if (parsed) {
        setCsvRunning(false);
        setCsv(parsed);
        const lastIdx = parsed.headers.length - 1;
        setTargetCol(lastIdx);
        setInputCols(parsed.headers.map((_, i) => i).filter((i) => i !== lastIdx));
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleExport = (lang: ExportLang) => {
    if (subMode === '2d' && net2DRef.current) {
      const out = generateStandaloneCode(net2DRef.current, lang, {
        title: `2D_${preset2D}`,
        inputLabels: ['X (-1..1)', 'Y (-1..1)'],
        outputLabels: ['Cyan (0)', 'Amber (1)'],
        taskType: 'classification',
      });
      triggerFileDownload(out.filename, out.code, out.mime);
      setExportNote(`Exportiert: ${out.filename} (0 Abhängigkeiten!)`);
      return;
    }
    if (subMode === 'csv' && csvNetRef.current && csvPrepared) {
      const out = generateStandaloneCode(csvNetRef.current, lang, {
        title: csv.name,
        inputLabels: csvPrepared.inputLabels,
        outputLabels: csvPrepared.outputLabels,
        taskType: csvPrepared.isClassification ? 'classification' : 'regression',
        normMeans: csvPrepared.means,
        normStds: csvPrepared.stds,
        targetMean: csvPrepared.isClassification ? undefined : csvPrepared.targetMean,
        targetStd: csvPrepared.isClassification ? undefined : csvPrepared.targetStd,
      });
      triggerFileDownload(out.filename, out.code, out.mime);
      setExportNote(`Exportiert: ${out.filename} (inkl. automatischer Normalisierung!)`);
    }
  };

  return (
    <div className="space-y-3">
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/30 bg-gradient-to-r from-emerald-950/35 via-slate-900/90 to-cyan-950/30 px-4 py-3">
        <div>
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-emerald-400" />
            <h2 className="text-sm font-bold text-white">{t.dataLabTitle}</h2>
          </div>
          <p className="mt-0.5 text-xs text-slate-400">{t.dataLabSub}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
            <button
              onClick={() => setSubMode('2d')}
              className={`rounded-md px-3 py-1 font-medium transition ${
                subMode === '2d'
                  ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {t.tab2D}
            </button>
            <button
              onClick={() => setSubMode('csv')}
              className={`rounded-md px-3 py-1 font-medium transition ${
                subMode === 'csv'
                  ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {t.tabCsv}
            </button>
            <button
              onClick={() => setSubMode('bridge')}
              className={`rounded-md px-3 py-1 font-medium transition ${
                subMode === 'bridge'
                  ? 'bg-violet-500/20 text-violet-200 ring-1 ring-violet-500/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {t.tabBridge}
            </button>
          </div>

          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-2 py-1 text-[11px]">
            <Download className="h-3.5 w-3.5 text-emerald-400" />
            <span className="text-slate-400">Export:</span>
            {(['js', 'py', 'c'] as ExportLang[]).map((l) => (
              <button
                key={l}
                onClick={() => handleExport(l)}
                className="rounded bg-slate-900 px-1.5 py-0.5 font-mono uppercase text-cyan-300 hover:bg-cyan-500/20"
              >
                .{l === 'c' ? 'h (C)' : l}
              </button>
            ))}
          </div>
        </div>
      </div>

      {exportNote && (
        <div className="flex items-center justify-between rounded-lg border border-emerald-500/30 bg-emerald-950/25 px-3 py-1.5 text-xs text-emerald-300">
          <span className="flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5" /> {exportNote}
          </span>
          <button onClick={() => setExportNote(null)} className="text-slate-400 hover:text-white">
            ✕
          </button>
        </div>
      )}

      {/* Friendly 3-Step Noob Quick-Start Guide per Tab */}
      {showQuickGuide && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-500/30 bg-cyan-950/15 px-3.5 py-2.5 text-xs">
          {subMode === '2d' && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-slate-200">
              <span className="font-bold text-cyan-300">👋 So funktioniert’s in 30 Sek:</span>
              <span><strong>1.</strong> Klick rechts auf <code className="rounded bg-slate-900 px-1 text-amber-300">0 Hidden</code> → sieh, wie XOR scheitert (nur gerade Linie!).</span>
              <span><strong>2.</strong> Schalte auf <code className="rounded bg-slate-900 px-1 text-emerald-300">2 Hidden [8, 6]</code> → die Trennlinie biegt sich live!</span>
              <span><strong>3.</strong> Klick ins Feld, um eigene Punkte zu malen.</span>
            </div>
          )}
          {subMode === 'csv' && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-slate-200">
              <span className="font-bold text-emerald-300">👋 So baust du deine erste echte Daten-KI:</span>
              <span><strong>1.</strong> Wähle ein 1-Klick-Beispiel (z. B. <strong>🏭 SPS-Wartung</strong>) oder lade eine eigene CSV.</span>
              <span><strong>2.</strong> Klick <strong>„KI auf CSV trainieren“</strong> → schau auf Macro F1 & Balken.</span>
              <span><strong>3.</strong> Tipp unten eigene Messwerte ein (z. B. <code className="rounded bg-slate-900 px-1 text-amber-300">Temp = 92</code>) → sieh die Live-Vorhersage!</span>
            </div>
          )}
          {subMode === 'bridge' && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-slate-200">
              <span className="font-bold text-violet-300">🔌 Für Entwickler (Black-Box):</span>
              <span><strong>1.</strong> Kopiere das Python-Skript unten & starte es im Terminal.</span>
              <span><strong>2.</strong> Klick <strong>„Verbinden & Trainieren“</strong> → NeuroArcade trainiert dein externes Programm live!</span>
            </div>
          )}
          <button
            onClick={() => setShowQuickGuide(false)}
            className="shrink-0 text-[11px] text-slate-400 hover:text-white"
          >
            Verstanden ✓
          </button>
        </div>
      )}

      {/* === SUB-MODE A: 2D DECISION BOUNDARY SANDBOX === */}
      {subMode === '2d' && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-6">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-[#080d1a] px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-1.5">
                {(['xor', 'circle', 'spiral', 'linear'] as Preset2D[]).map((p) => (
                  <button
                    key={p}
                    onClick={() => {
                      setPreset2D(p);
                      setPoints(make2DDataset(p));
                      reset2DNet();
                    }}
                    className={`rounded-md px-2.5 py-1 font-mono uppercase transition ${
                      preset2D === p
                        ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                        : 'bg-slate-900 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {p}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => setRunning2D((r) => !r)}
                  className="flex items-center gap-1 rounded-md bg-emerald-500/20 px-2.5 py-1 font-medium text-emerald-300 ring-1 ring-emerald-500/40"
                >
                  {running2D ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {running2D ? 'Pause' : 'Trainieren'}
                </button>
                <button
                  onClick={reset2DNet}
                  className="rounded-md bg-slate-900 p-1.5 text-slate-300 hover:bg-slate-800"
                  title="Netz neu initialisieren"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#050811] p-2">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px]">
                <span className="text-slate-400">
                  Klick ins Feld, um eigene Punkte zu malen ({points.length} Punkte):
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    onClick={() => setPaintClass(0)}
                    className={`rounded px-2 py-0.5 font-mono ${
                      paintClass === 0
                        ? 'bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400'
                        : 'bg-slate-900 text-slate-400'
                    }`}
                  >
                    ● Cyan (0)
                  </button>
                  <button
                    onClick={() => setPaintClass(1)}
                    className={`rounded px-2 py-0.5 font-mono ${
                      paintClass === 1
                        ? 'bg-amber-500/25 text-amber-200 ring-1 ring-amber-400'
                        : 'bg-slate-900 text-slate-400'
                    }`}
                  >
                    ● Amber (1)
                  </button>
                </div>
              </div>
              <canvas
                ref={canvas2DRef}
                width={480}
                height={360}
                onClick={handleCanvasClick}
                className="w-full cursor-crosshair touch-none rounded-lg border border-slate-800/80"
              />
            </div>

            <div className="grid grid-cols-3 gap-2 font-mono text-xs">
              <div className="rounded-lg border border-slate-800 bg-[#080d1a] p-2.5">
                <div className="text-[10px] uppercase text-slate-500">Epoche</div>
                <div className="text-base font-bold text-white">{epoch2D}</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#080d1a] p-2.5">
                <div className="text-[10px] uppercase text-slate-500">Genauigkeit</div>
                <div className="text-base font-bold text-emerald-400">{metrics2D.acc}%</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#080d1a] p-2.5">
                <div className="text-[10px] uppercase text-slate-500">Loss (Fehler)</div>
                <div className="text-base font-bold text-cyan-300">{metrics2D.loss.toFixed(3)}</div>
              </div>
            </div>
          </div>

          <div className="space-y-3 lg:col-span-6">
            <NeuralGraph
              snapshot={snap2D}
              inputLabels={['X-Koordinate', 'Y-Koordinate']}
              actionLabels={['Cyan (Klasse 0)', 'Amber (Klasse 1)']}
              compact
            />

            <div className="space-y-3 rounded-xl border border-slate-800 bg-[#080d1a] p-3.5 text-xs">
              <div className="flex items-center gap-1.5 font-semibold uppercase tracking-wider text-cyan-400">
                <Layers className="h-3.5 w-3.5" /> Architektur-Experiment (Aha-Effekt!)
              </div>
              <p className="text-slate-400">
                Probiere <strong className="text-white">„0 Hidden“</strong> bei <strong className="text-amber-300">XOR</strong> oder{' '}
                <strong className="text-amber-300">Circle</strong> — ohne versteckte Schicht kann ein
                Netz nur eine gerade Linie ziehen! Schalte dann auf <strong className="text-emerald-300">1–2 Hidden Layers</strong> um.
              </p>
              <div className="flex flex-wrap gap-1.5">
                {[
                  { label: '0 Hidden (nur gerade Linie)', h: [] as number[] },
                  { label: '1 Hidden [6]', h: [6] },
                  { label: '2 Hidden [8, 6]', h: [8, 6] },
                  { label: 'Tief [12, 10, 6]', h: [12, 10, 6] },
                ].map((opt) => {
                  const active = JSON.stringify(hidden2D) === JSON.stringify(opt.h);
                  return (
                    <button
                      key={opt.label}
                      onClick={() => setHidden2D(opt.h)}
                      className={`rounded-lg px-2.5 py-1.5 font-mono text-[11px] transition ${
                        active
                          ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                          : 'bg-slate-900 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
              <div className="flex flex-wrap items-center gap-4 pt-1">
                <label className="flex items-center gap-2 text-slate-300">
                  Aktivierung:
                  <select
                    value={act2D}
                    onChange={(e) => setAct2D(e.target.value as ActivationType)}
                    className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-[11px]"
                  >
                    <option value="tanh">tanh (weich)</option>
                    <option value="relu">relu (eckig)</option>
                    <option value="sigmoid">sigmoid</option>
                  </select>
                </label>
                <label className="flex items-center gap-2 text-slate-300">
                  Lernrate ({lr2D.toFixed(3)}):
                  <input
                    type="range"
                    min={0.005}
                    max={0.08}
                    step={0.005}
                    value={lr2D}
                    onChange={(e) => setLr2D(Number(e.target.value))}
                    className="w-24 accent-cyan-400"
                  />
                </label>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* === SUB-MODE B: REAL CSV TABULAR ML === */}
      {subMode === 'csv' && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-7">
            {/* Dataset Loader Bar */}
            <div className="rounded-xl border border-slate-800 bg-[#080d1a] p-3 text-xs">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-white">
                  Datensatz: <span className="text-emerald-300">{csv.name}</span> ({csv.rows.length}{' '}
                  Zeilen)
                </span>
                <label className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-3 py-1 font-medium text-cyan-200 hover:bg-cyan-500/25">
                  <Upload className="h-3.5 w-3.5" />
                  Eigene .CSV laden
                  <input type="file" accept=".csv,.txt" onChange={handleCsvUpload} className="hidden" />
                </label>
              </div>
              <div className="flex flex-wrap gap-1.5">
                <span className="self-center text-[11px] text-slate-500">1-Klick Beispiele:</span>
                {[
                  { id: 'plc' as const, label: '🏭 SPS / Maschinen-Wartung' },
                  { id: 'housing' as const, label: '🏠 Immobilienpreise' },
                  { id: 'churn' as const, label: '📱 Kunden-Abwanderung' },
                ].map((s) => (
                  <button
                    key={s.id}
                    onClick={() => {
                      setCsvRunning(false);
                      const d = generateSampleCSV(s.id);
                      setCsv(d);
                      setTargetCol(d.headers.length - 1);
                      setInputCols(d.headers.map((_, i) => i).filter((i) => i !== d.headers.length - 1));
                    }}
                    className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-300 hover:border-emerald-500/40 hover:text-white"
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Column Role Picker */}
            <div className="rounded-xl border border-slate-800 bg-[#080d1a] p-3 text-xs">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold uppercase tracking-wider text-cyan-400">
                  Spalten auswählen (Inputs vs. Ziel-Spalte)
                </span>
                {csvPrepared && (
                  <span className="rounded bg-slate-900 px-2 py-0.5 font-mono text-[10.5px] text-emerald-300">
                    Modus: {csvPrepared.isClassification ? 'Klassifikation' : 'Regression (Zahlenwert)'} · 80/20 Split
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {csv.headers.map((h, idx) => {
                  const isTarget = idx === targetCol;
                  const isIn = inputCols.includes(idx) && !isTarget;
                  return (
                    <div
                      key={idx}
                      className={`flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] ${
                        isTarget
                          ? 'border-amber-500/50 bg-amber-500/15 text-amber-200'
                          : isIn
                            ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                            : 'border-slate-800 bg-slate-950 text-slate-500'
                      }`}
                    >
                      <button
                        onClick={() => {
                          if (isTarget) return;
                          setInputCols((prev) =>
                            prev.includes(idx) ? prev.filter((c) => c !== idx) : [...prev, idx]
                          );
                        }}
                        className="font-mono"
                        title="Als Input-Spalte ein-/ausschalten"
                      >
                        {isTarget ? '🎯' : isIn ? '☑' : '☐'} {h}
                      </button>
                      {!isTarget && (
                        <button
                          onClick={() => {
                            setTargetCol(idx);
                            setInputCols((prev) => prev.filter((c) => c !== idx));
                          }}
                          className="ml-1 rounded bg-slate-900/80 px-1 text-[9.5px] text-amber-300 hover:bg-amber-500/20"
                          title="Als Ziel-Spalte setzen"
                        >
                          Ziel
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Train Controls + Metrics */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-[#080d1a] px-3 py-2.5 text-xs">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setCsvRunning((r) => !r)}
                  disabled={!csvPrepared}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold transition ${
                    csvRunning
                      ? 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40'
                      : 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                  }`}
                >
                  {csvRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {csvRunning ? 'Training pausieren' : 'KI auf CSV trainieren'}
                </button>
                <button
                  onClick={() => {
                    setCsvRunning(false);
                    resetCsvNet();
                  }}
                  className="rounded-lg bg-slate-900 p-1.5 text-slate-300 hover:bg-slate-800"
                  title="Neu initialisieren"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
                <span className="text-slate-400">
                  Epoche: <strong className="text-white">{csvEpoch}</strong>
                </span>
                <span className="text-slate-400">
                  Loss: <strong className="text-cyan-300">{csvMetrics.trainLoss}</strong>
                </span>
                <span className="text-slate-400">
                  {csvMetrics.metricLabel}:{' '}
                  <strong className="text-emerald-400">
                    {csvMetrics.valMetric}
                    {csvMetrics.taskType === 'classification' ? '%' : ''}
                  </strong>
                </span>
              </div>
            </div>

            {/* Feature Importance (Input Saliency) */}
            {csvPrepared && (
              <div className="rounded-xl border border-slate-800 bg-[#080d1a] p-3 text-xs">
                <div className="mb-2 flex items-center gap-1.5 font-semibold uppercase tracking-wider text-violet-300">
                  <Sparkles className="h-3.5 w-3.5" /> Welche Spalte ist für die KI am wichtigsten?
                </div>
                <div className="space-y-1.5">
                  {csvPrepared.inputLabels.map((lbl, idx) => {
                    const pct = Math.round((csvSaliency[idx] ?? 0) * 100);
                    return (
                      <div key={lbl} className="flex items-center gap-2 font-mono text-[11px]">
                        <span className="w-36 truncate text-slate-300">{lbl}</span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-900">
                          <div
                            className="h-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all"
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span className="w-9 text-right text-cyan-300">{pct}%</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Confusion Matrix + Macro F1-Score (exposes class imbalance!) */}
            {csvPrepared && csvPrepared.isClassification && csvMetrics.confusion.length > 0 && (
              <div className="rounded-xl border border-slate-800 bg-[#080d1a] p-3 text-xs">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-semibold uppercase tracking-wider text-amber-300">
                    Confusion Matrix (Validierungs-Split · Anti-Leakage ✓)
                  </span>
                  <span className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-bold text-amber-300">
                    Macro F1: {csvMetrics.f1Score}%
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse font-mono text-[10.5px]">
                    <thead>
                      <tr className="text-slate-500">
                        <th className="p-1 text-left">Echt \ Vorhersage</th>
                        {csvPrepared.outputLabels.map((lbl) => (
                          <th key={lbl} className="p-1 text-center text-cyan-300">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {csvMetrics.confusion.map((row, rIdx) => (
                        <tr key={rIdx} className="border-t border-slate-800/80">
                          <td className="p-1 font-semibold text-slate-300">
                            {csvPrepared.outputLabels[rIdx]}
                          </td>
                          {row.map((cnt, cIdx) => {
                            const isDiag = rIdx === cIdx;
                            return (
                              <td
                                key={cIdx}
                                className={`p-1 text-center font-bold ${
                                  isDiag
                                    ? 'bg-emerald-500/15 text-emerald-300'
                                    : cnt > 0
                                      ? 'bg-rose-500/15 text-rose-300'
                                      : 'text-slate-600'
                                }`}
                              >
                                {cnt}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* Live Prediction Tester */}
            {csvPrepared && (
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/10 p-3.5 text-xs">
                <div className="mb-2 flex items-center justify-between">
                  <span className="flex items-center gap-1.5 font-semibold uppercase tracking-wider text-emerald-300">
                    <Sliders className="h-3.5 w-3.5" /> Live-Vorhersage testen (eigene Werte)
                  </span>
                  <span className="rounded-lg bg-emerald-500/20 px-2.5 py-1 font-mono text-xs font-bold text-emerald-200">
                    Vorhersage: {testPredText}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                  {csvPrepared.inputLabels.map((lbl, idx) => (
                    <label
                      key={lbl}
                      className="rounded-lg border border-slate-800 bg-slate-950/80 p-2"
                    >
                      <div className="mb-1 truncate font-mono text-[10px] text-slate-400">{lbl}</div>
                      <input
                        type="number"
                        step="any"
                        value={testInputs[idx] ?? 0}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setTestInputs((prev) => prev.map((x, i) => (i === idx ? v : x)));
                        }}
                        className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-xs text-white"
                      />
                    </label>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="space-y-3 lg:col-span-5">
            <NeuralGraph
              snapshot={csvSnap}
              inputLabels={csvPrepared?.inputLabels ?? []}
              actionLabels={csvPrepared?.outputLabels ?? []}
              compact
            />
            <div className="space-y-2.5 rounded-xl border border-slate-800 bg-[#080d1a] p-3 text-xs">
              <div className="font-semibold uppercase tracking-wider text-cyan-400">
                CSV-Netzwerk-Settings
              </div>
              <div className="flex flex-wrap gap-1.5">
                {[
                  { label: 'Kompakt [8]', h: [8] },
                  { label: 'Standard [12, 8]', h: [12, 8] },
                  { label: 'Groß [24, 16]', h: [24, 16] },
                ].map((opt) => (
                  <button
                    key={opt.label}
                    onClick={() => setCsvHidden(opt.h)}
                    className={`rounded-lg px-2.5 py-1 font-mono text-[11px] ${
                      JSON.stringify(csvHidden) === JSON.stringify(opt.h)
                        ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                        : 'bg-slate-900 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <label className="flex items-center gap-1.5 text-slate-300">
                  Aktivierung:
                  <select
                    value={csvAct}
                    onChange={(e) => setCsvAct(e.target.value as ActivationType)}
                    className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-[11px]"
                  >
                    <option value="tanh">tanh</option>
                    <option value="relu">relu</option>
                    <option value="leakyRelu">leakyRelu</option>
                  </select>
                </label>
                <label className="flex items-center gap-1.5 text-slate-300">
                  LR ({csvLr.toFixed(3)}):
                  <input
                    type="range"
                    min={0.002}
                    max={0.05}
                    step={0.002}
                    value={csvLr}
                    onChange={(e) => setCsvLr(Number(e.target.value))}
                    className="w-20 accent-emerald-400"
                  />
                </label>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* === SUB-MODE C: EXTERNAL BLACK-BOX WEBSOCKET BRIDGE === */}
      {subMode === 'bridge' && <ExternalBridgePanel />}
    </div>
  );
};
