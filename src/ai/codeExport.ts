import { NeuralNetwork } from './neuralNet';

export type ExportLang = 'js' | 'py' | 'c';

export interface CodeExportOptions {
  title: string;
  inputLabels: string[];
  outputLabels: string[];
  taskType?: 'game' | 'classification' | 'regression';
  /** Optional Z-score normalization for CSV / Supervised models */
  normMeans?: number[];
  normStds?: number[];
  targetMean?: number;
  targetStd?: number;
}

/**
 * Generates zero-dependency standalone inference code in JavaScript, Python, or C/Arduino.
 * Compact NeuroArcade networks (e.g. 203 params) fit in < 2 KB and run anywhere!
 */
export function generateStandaloneCode(
  net: NeuralNetwork,
  lang: ExportLang,
  opts: CodeExportOptions
): { filename: string; mime: string; code: string } {
  const data = net.serialize();
  const safeName = opts.title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') || 'neuro_model';
  const paramCount = net.paramCount();

  if (lang === 'js') {
    const code = `/**
 * NeuroArcade Standalone KI-Export (JavaScript — 0 Dependencies)
 * Modell: ${opts.title} (${data.layerSizes.join(' -> ')}, ${paramCount} Parameter)
 * Inputs:  ${JSON.stringify(opts.inputLabels)}
 * Outputs: ${JSON.stringify(opts.outputLabels)}
 */
export const MODEL = ${JSON.stringify(
      {
        layerSizes: data.layerSizes,
        activations: data.activations,
        weights: data.weights,
        biases: data.biases,
        normMeans: opts.normMeans ?? null,
        normStds: opts.normStds ?? null,
        targetMean: opts.targetMean ?? null,
        targetStd: opts.targetStd ?? null,
      },
      null,
      2
    )};

function activate(x, fn) {
  if (fn === 'relu') return x > 0 ? x : 0;
  if (fn === 'leakyRelu') return x > 0 ? x : 0.05 * x;
  if (fn === 'tanh') return Math.tanh(x);
  if (fn === 'sigmoid') return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
  return x;
}

export function predict(rawInputs) {
  let a = rawInputs.map((v, i) =>
    MODEL.normMeans && MODEL.normStds
      ? (v - MODEL.normMeans[i]) / (MODEL.normStds[i] || 1)
      : v
  );
  for (let l = 0; l < MODEL.weights.length; l++) {
    const W = MODEL.weights[l], B = MODEL.biases[l], act = MODEL.activations[l];
    const inSize = MODEL.layerSizes[l], outSize = MODEL.layerSizes[l + 1];
    const next = new Array(outSize);
    for (let o = 0; o < outSize; o++) {
      let sum = B[o];
      for (let i = 0; i < inSize; i++) sum += W[o * inSize + i] * a[i];
      next[o] = activate(sum, act);
    }
    a = next;
  }
  if (MODEL.targetMean !== null && MODEL.targetStd !== null) {
    return a.map((v) => v * MODEL.targetStd + MODEL.targetMean);
  }
  return a;
}

export function predictClass(rawInputs) {
  const out = predict(rawInputs);
  let best = 0;
  for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i;
  return { index: best, label: ${JSON.stringify(opts.outputLabels)}[best] ?? String(best), scores: out };
}
`;
    return { filename: `${safeName}.js`, mime: 'text/javascript', code };
  }

  if (lang === 'py') {
    const code = `"""
NeuroArcade Standalone KI-Export (Pure Python — 0 Dependencies!)
Modell: ${opts.title} (${data.layerSizes.join(' -> ')}, ${paramCount} Parameter)
Inputs:  ${JSON.stringify(opts.inputLabels)}
Outputs: ${JSON.stringify(opts.outputLabels)}
"""
import math

LAYER_SIZES = ${JSON.stringify(data.layerSizes)}
ACTIVATIONS = ${JSON.stringify(data.activations)}
WEIGHTS = ${JSON.stringify(data.weights)}
BIASES = ${JSON.stringify(data.biases)}
OUTPUT_LABELS = ${JSON.stringify(opts.outputLabels)}
NORM_MEANS = ${opts.normMeans ? JSON.stringify(opts.normMeans) : 'None'}
NORM_STDS = ${opts.normStds ? JSON.stringify(opts.normStds) : 'None'}
TARGET_MEAN = ${opts.targetMean !== undefined ? opts.targetMean : 'None'}
TARGET_STD = ${opts.targetStd !== undefined ? opts.targetStd : 'None'}


def _activate(x: float, fn: str) -> float:
    if fn == "relu":
        return x if x > 0.0 else 0.0
    if fn == "leakyRelu":
        return x if x > 0.0 else 0.05 * x
    if fn == "tanh":
        return math.tanh(x)
    if fn == "sigmoid":
        c = max(-30.0, min(30.0, x))
        return 1.0 / (1.0 + math.exp(-c))
    return x


def predict(raw_inputs: list[float]) -> list[float]:
    if NORM_MEANS is not None and NORM_STDS is not None:
        a = [(raw_inputs[i] - NORM_MEANS[i]) / (NORM_STDS[i] or 1.0) for i in range(len(raw_inputs))]
    else:
        a = list(raw_inputs)
    for l in range(len(WEIGHTS)):
        w, b, act = WEIGHTS[l], BIASES[l], ACTIVATIONS[l]
        in_sz, out_sz = LAYER_SIZES[l], LAYER_SIZES[l + 1]
        nxt = []
        for o in range(out_sz):
            s = b[o]
            base = o * in_sz
            for i in range(in_sz):
                s += w[base + i] * a[i]
            nxt.append(_activate(s, act))
        a = nxt
    if TARGET_MEAN is not None and TARGET_STD is not None:
        return [v * TARGET_STD + TARGET_MEAN for v in a]
    return a


def predict_class(raw_inputs: list[float]) -> tuple[int, str, list[float]]:
    out = predict(raw_inputs)
    best = max(range(len(out)), key=lambda i: out[i])
    return best, OUTPUT_LABELS[best] if best < len(OUTPUT_LABELS) else str(best), out


if __name__ == "__main__":
    print("=" * 56)
    print(f"NeuroArcade Standalone KI: ${opts.title}")
    print(f"Architektur: {LAYER_SIZES} | Outputs: {OUTPUT_LABELS}")
    print("Tipp: Im eigenen Python-Code einfach importieren:")
    print("  from ${safeName} import predict, predict_class")
    print("=" * 56)
    try:
        while True:
            print("\\nWerte eingeben (Enter = Beispiel mit 0.0, 'q' = Beenden):")
            vals = []
            aborted = False
            for idx, lbl in enumerate(${JSON.stringify(opts.inputLabels)}):
                raw = input(f"  [{idx+1}/{len(${JSON.stringify(opts.inputLabels)})}] {lbl}: ").strip()
                if raw.lower() in ("q", "exit", "quit"):
                    aborted = True
                    break
                vals.append(float(raw.replace(",", ".")) if raw else 0.0)
            if aborted:
                break
            idx, label, scores = predict_class(vals)
            print(f"--> Vorhersage: {label} (Index {idx}) | Rohwerte: {[round(s, 3) for s in scores]}")
    except (EOFError, KeyboardInterrupt):
        pass
    try:
        input("\\nEnter druecken zum Schliessen...")
    except EOFError:
        pass
`;
    return { filename: `${safeName}.py`, mime: 'text/x-python', code };
  }

  // C / Arduino / ESP32 Header
  const maxLayer = Math.max(...data.layerSizes);
  const weightDecls = data.weights
    .map(
      (w, l) =>
        `static const float W${l}[${w.length}] = { ${w.map((v) => v.toFixed(5) + 'f').join(', ')} };\n` +
        `static const float B${l}[${data.biases[l].length}] = { ${data.biases[l].map((v) => v.toFixed(5) + 'f').join(', ')} };`
    )
    .join('\n');

  const actFn = (act: string) => {
    if (act === 'relu') return 's > 0.0f ? s : 0.0f';
    if (act === 'leakyRelu') return 's > 0.0f ? s : 0.05f * s';
    if (act === 'tanh') return 'tanhf(s)';
    if (act === 'sigmoid') return '1.0f / (1.0f + expf(-s))';
    return 's';
  };

  const layerLoops = data.weights
    .map((_, l) => {
      const inSz = data.layerSizes[l];
      const outSz = data.layerSizes[l + 1];
      const src = l % 2 === 0 ? 'bufA' : 'bufB';
      const dst = l % 2 === 0 ? 'bufB' : 'bufA';
      return `  for (int o = 0; o < ${outSz}; o++) {
    float s = B${l}[o];
    for (int i = 0; i < ${inSz}; i++) s += W${l}[o * ${inSz} + i] * ${src}[i];
    ${dst}[o] = ${actFn(data.activations[l])};
  }`;
    })
    .join('\n');

  const finalBuf = data.weights.length % 2 === 0 ? 'bufA' : 'bufB';
  const outSz = data.layerSizes[data.layerSizes.length - 1];
  const inSz = data.layerSizes[0];
  const normBlock =
    opts.normMeans && opts.normStds
      ? `static const float NORM_M[${inSz}] = { ${opts.normMeans.map((v) => v.toFixed(5) + 'f').join(', ')} };
static const float NORM_S[${inSz}] = { ${opts.normStds.map((v) => (v || 1).toFixed(5) + 'f').join(', ')} };`
      : '';

  const initBufA =
    opts.normMeans && opts.normStds
      ? `for (int i = 0; i < ${inSz}; i++) bufA[i] = (inputs[i] - NORM_M[i]) / NORM_S[i];`
      : `for (int i = 0; i < ${inSz}; i++) bufA[i] = inputs[i];`;

  const denormLine =
    opts.targetMean !== undefined && opts.targetStd !== undefined
      ? `outputs[o] = ${finalBuf}[o] * ${opts.targetStd.toFixed(5)}f + ${opts.targetMean.toFixed(5)}f;`
      : `outputs[o] = ${finalBuf}[o];`;

  const code = `/*
 * NeuroArcade Standalone KI-Export (C / Arduino / ESP32 — 0 Dependencies!)
 * Modell: ${opts.title} (${data.layerSizes.join(' -> ')}, ${paramCount} Parameter)
 * RAM-Bedarf: ~${maxLayer * 8} Bytes!
 */
#pragma once
#include <math.h>

${weightDecls}
${normBlock}

static inline void neuro_predict(const float inputs[${inSz}], float outputs[${outSz}]) {
  float bufA[${maxLayer}];
  float bufB[${maxLayer}];
  ${initBufA}
${layerLoops}
  for (int o = 0; o < ${outSz}; o++) {
    ${denormLine}
  }
}

static inline int neuro_predict_class(const float inputs[${inSz}]) {
  float out[${outSz}];
  neuro_predict(inputs, out);
  int best = 0;
  for (int i = 1; i < ${outSz}; i++) if (out[i] > out[best]) best = i;
  return best;
}
`;
  return { filename: `${safeName}.h`, mime: 'text/plain', code };
}

export function triggerFileDownload(filename: string, content: string, mime = 'text/plain'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
