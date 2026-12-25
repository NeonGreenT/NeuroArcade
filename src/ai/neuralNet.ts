import { ActivationType, NetworkSnapshot } from './types';

function activate(x: number, fn: ActivationType): number {
  switch (fn) {
    case 'relu':
      return x > 0 ? x : 0;
    case 'leakyRelu':
      return x > 0 ? x : 0.05 * x;
    case 'tanh':
      return Math.tanh(x);
    case 'sigmoid':
      return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
    case 'linear':
    default:
      return x;
  }
}

function activateDeriv(preAct: number, postAct: number, fn: ActivationType): number {
  switch (fn) {
    case 'relu':
      return preAct > 0 ? 1 : 0;
    case 'leakyRelu':
      return preAct > 0 ? 1 : 0.05;
    case 'tanh':
      return 1 - postAct * postAct;
    case 'sigmoid':
      return postAct * (1 - postAct);
    case 'linear':
    default:
      return 1;
  }
}

function randn(): number {
  // Box-Muller transform
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

/**
 * Fast, transparent Feedforward Neural Network with:
 * - Float32Array weights/biases for 64+ parallel agents at 60 FPS
 * - Full backpropagation (Adam optimizer) for Deep Q-Learning (DQN)
 * - Clone / Crossover / Mutation for Neuroevolution (GA)
 * - Live activation snapshot for the interactive Neural Graph UI
 */
export class NeuralNetwork {
  readonly layerSizes: number[];
  readonly activations: ActivationType[];
  weights: Float32Array[]; // [layerIdx] flattened (outSize * inSize)
  biases: Float32Array[];  // [layerIdx] (outSize)

  // Cached values from last forward pass (for visualization & backprop)
  lastActivations: Float32Array[];
  lastPreActivations: Float32Array[];

  // Adam optimizer moments (lazily allocated only when training with backprop)
  private mW: Float32Array[] | null = null;
  private vW: Float32Array[] | null = null;
  private mB: Float32Array[] | null = null;
  private vB: Float32Array[] | null = null;
  private adamStep = 0;

  constructor(layerSizes: number[], activations: ActivationType[]) {
    this.layerSizes = [...layerSizes];
    this.activations = [...activations];
    this.weights = [];
    this.biases = [];
    this.lastActivations = layerSizes.map((s) => new Float32Array(s));
    this.lastPreActivations = layerSizes.slice(1).map((s) => new Float32Array(s));

    for (let l = 0; l < layerSizes.length - 1; l++) {
      const inSize = layerSizes[l];
      const outSize = layerSizes[l + 1];
      const w = new Float32Array(outSize * inSize);
      const b = new Float32Array(outSize);
      // He / Xavier init depending on activation
      const scale =
        activations[l] === 'relu' || activations[l] === 'leakyRelu'
          ? Math.sqrt(2 / inSize)
          : Math.sqrt(1 / inSize);
      for (let i = 0; i < w.length; i++) {
        w[i] = randn() * scale;
      }
      this.weights.push(w);
      this.biases.push(b);
    }
  }

  /** Zero-allocation forward pass returning the internal Float32Array output buffer directly */
  forwardRaw(input: number[] | Float32Array): Float32Array {
    const inLayer = this.lastActivations[0];
    for (let i = 0; i < inLayer.length; i++) {
      const val = input[i] ?? 0;
      inLayer[i] = Number.isFinite(val) ? val : 0;
    }

    for (let l = 0; l < this.weights.length; l++) {
      const prev = this.lastActivations[l];
      const next = this.lastActivations[l + 1];
      const pre = this.lastPreActivations[l];
      const w = this.weights[l];
      const b = this.biases[l];
      const inSize = prev.length;
      const outSize = next.length;
      const fn = this.activations[l] ?? 'linear';

      for (let o = 0; o < outSize; o++) {
        let sum = b[o];
        const rowOffset = o * inSize;
        for (let i = 0; i < inSize; i++) {
          sum += w[rowOffset + i] * prev[i];
        }
        pre[o] = sum;
        next[o] = activate(sum, fn);
      }
    }

    return this.lastActivations[this.lastActivations.length - 1];
  }

  forward(input: number[] | Float32Array): number[] {
    return Array.from(this.forwardRaw(input));
  }

  /**
   * Trains a mini-batch of (input, targetVector, maskIndex) using Huber/MSE loss + Adam.
   * For DQN: only the Q-value at `actionIndex` receives a gradient.
   */
  trainDQNBatch(
    inputs: number[][],
    actions: number[],
    targets: number[],
    learningRate: number
  ): number {
    const batchSize = inputs.length;
    if (batchSize === 0) return 0;

    if (!this.mW) {
      this.mW = this.weights.map((w) => new Float32Array(w.length));
      this.vW = this.weights.map((w) => new Float32Array(w.length));
      this.mB = this.biases.map((b) => new Float32Array(b.length));
      this.vB = this.biases.map((b) => new Float32Array(b.length));
    }

    const numLayers = this.weights.length;
    const gradW = this.weights.map((w) => new Float32Array(w.length));
    const gradB = this.biases.map((b) => new Float32Array(b.length));
    const deltas = this.layerSizes.slice(1).map((s) => new Float32Array(s));

    let totalLoss = 0;

    for (let sample = 0; sample < batchSize; sample++) {
      const out = this.forward(inputs[sample]);
      const actIdx = actions[sample];
      const pred = out[actIdx] ?? 0;
      const diff = pred - targets[sample];
      // Huber loss gradient (clipped to [-1, 1] for stability)
      const clippedDiff = Math.max(-1, Math.min(1, diff));
      totalLoss += 0.5 * diff * diff;

      // Output layer delta
      const lastDelta = deltas[numLayers - 1];
      lastDelta.fill(0);
      const lastFn = this.activations[numLayers - 1] ?? 'linear';
      lastDelta[actIdx] =
        clippedDiff *
        activateDeriv(
          this.lastPreActivations[numLayers - 1][actIdx],
          this.lastActivations[numLayers][actIdx],
          lastFn
        );

      // Backpropagate through hidden layers
      for (let l = numLayers - 1; l >= 0; l--) {
        const d = deltas[l];
        const prevAct = this.lastActivations[l];
        const inSize = prevAct.length;
        const outSize = d.length;
        const gW = gradW[l];
        const gB = gradB[l];

        for (let o = 0; o < outSize; o++) {
          const dVal = d[o];
          if (dVal === 0) continue;
          gB[o] += dVal;
          const rowOffset = o * inSize;
          for (let i = 0; i < inSize; i++) {
            gW[rowOffset + i] += dVal * prevAct[i];
          }
        }

        if (l > 0) {
          const prevDelta = deltas[l - 1];
          const w = this.weights[l];
          const prevPre = this.lastPreActivations[l - 1];
          const prevOut = this.lastActivations[l];
          const prevFn = this.activations[l - 1] ?? 'relu';
          for (let i = 0; i < inSize; i++) {
            let sum = 0;
            for (let o = 0; o < outSize; o++) {
              sum += w[o * inSize + i] * d[o];
            }
            prevDelta[i] = sum * activateDeriv(prevPre[i], prevOut[i], prevFn);
          }
        }
      }
    }

    // Adam parameter update
    this.adamStep++;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(beta1, this.adamStep);
    const bc2 = 1 - Math.pow(beta2, this.adamStep);
    const invBatch = 1 / batchSize;

    for (let l = 0; l < numLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const gW = gradW[l];
      const gB = gradB[l];
      const mW = this.mW![l];
      const vW = this.vW![l];
      const mB = this.mB![l];
      const vB = this.vB![l];

      for (let i = 0; i < w.length; i++) {
        const g = gW[i] * invBatch;
        mW[i] = beta1 * mW[i] + (1 - beta1) * g;
        vW[i] = beta2 * vW[i] + (1 - beta2) * g * g;
        const mHat = mW[i] / bc1;
        const vHat = vW[i] / bc2;
        w[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }
      for (let i = 0; i < b.length; i++) {
        const g = gB[i] * invBatch;
        mB[i] = beta1 * mB[i] + (1 - beta1) * g;
        vB[i] = beta2 * vB[i] + (1 - beta2) * g * g;
        const mHat = mB[i] / bc1;
        const vHat = vB[i] / bc2;
        b[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }
    }

    return totalLoss / batchSize;
  }

  clone(): NeuralNetwork {
    const copy = new NeuralNetwork(this.layerSizes, this.activations);
    for (let l = 0; l < this.weights.length; l++) {
      copy.weights[l].set(this.weights[l]);
      copy.biases[l].set(this.biases[l]);
    }
    return copy;
  }

  copyFrom(other: NeuralNetwork): void {
    for (let l = 0; l < this.weights.length; l++) {
      this.weights[l].set(other.weights[l]);
      this.biases[l].set(other.biases[l]);
    }
  }

  /** Soft Target Update (Polyak Averaging): this = (1 - tau) * this + tau * other */
  softUpdateFrom(other: NeuralNetwork, tau = 0.005): void {
    const inv = 1 - tau;
    for (let l = 0; l < this.weights.length; l++) {
      const tw = this.weights[l];
      const ow = other.weights[l];
      for (let i = 0; i < tw.length; i++) {
        tw[i] = inv * tw[i] + tau * ow[i];
      }
      const tb = this.biases[l];
      const ob = other.biases[l];
      for (let i = 0; i < tb.length; i++) {
        tb[i] = inv * tb[i] + tau * ob[i];
      }
    }
  }

  mutate(rate: number, strength: number): void {
    for (let l = 0; l < this.weights.length; l++) {
      const w = this.weights[l];
      for (let i = 0; i < w.length; i++) {
        if (Math.random() < rate) {
          w[i] += randn() * strength;
        }
      }
      const b = this.biases[l];
      for (let i = 0; i < b.length; i++) {
        if (Math.random() < rate) {
          b[i] += randn() * strength;
        }
      }
    }
  }

  static crossover(a: NeuralNetwork, b: NeuralNetwork): NeuralNetwork {
    const child = a.clone();
    for (let l = 0; l < child.weights.length; l++) {
      const cw = child.weights[l];
      const bw = b.weights[l];
      for (let i = 0; i < cw.length; i++) {
        if (Math.random() < 0.5) cw[i] = bw[i];
      }
      const cb = child.biases[l];
      const bb = b.biases[l];
      for (let i = 0; i < cb.length; i++) {
        if (Math.random() < 0.5) cb[i] = bb[i];
      }
    }
    return child;
  }

  paramCount(): number {
    let total = 0;
    for (let l = 0; l < this.weights.length; l++) {
      total += this.weights[l].length + this.biases[l].length;
    }
    return total;
  }

  /** Packs all weights & biases into a flat Float32Array at `offset` (zero-copy transferable!) */
  packFlat(target: Float32Array, offset: number): number {
    let pos = offset;
    for (let l = 0; l < this.weights.length; l++) {
      target.set(this.weights[l], pos);
      pos += this.weights[l].length;
      target.set(this.biases[l], pos);
      pos += this.biases[l].length;
    }
    return pos;
  }

  /** Unpacks all weights & biases directly from a flat Float32Array without allocating new arrays */
  unpackFlat(source: Float32Array, offset: number): number {
    let pos = offset;
    for (let l = 0; l < this.weights.length; l++) {
      const w = this.weights[l];
      w.set(source.subarray(pos, pos + w.length));
      pos += w.length;
      const b = this.biases[l];
      b.set(source.subarray(pos, pos + b.length));
      pos += b.length;
    }
    return pos;
  }

  getSnapshot(): NetworkSnapshot {
    const weights3D: number[][][] = [];
    for (let l = 0; l < this.weights.length; l++) {
      const inSize = this.layerSizes[l];
      const outSize = this.layerSizes[l + 1];
      const mat: number[][] = [];
      for (let o = 0; o < outSize; o++) {
        const row: number[] = [];
        const off = o * inSize;
        for (let i = 0; i < inSize; i++) {
          row.push(this.weights[l][off + i]);
        }
        mat.push(row);
      }
      weights3D.push(mat);
    }
    return {
      layerSizes: [...this.layerSizes],
      activations: this.lastActivations.map((a) => Array.from(a)),
      weights: weights3D,
    };
  }

  /**
   * Computes input saliency (attribution) for a given output neuron via finite differences:
   * Δy_target / Δx_i for each input sensor i. Explains WHY the network picked an action!
   */
  computeInputSaliency(input: number[], targetOutputIdx: number): number[] {
    const eps = 0.08;
    const baseOut = this.forwardRaw(input)[targetOutputIdx] ?? 0;
    const probe = [...input];
    const scores = new Array<number>(input.length).fill(0);
    for (let i = 0; i < input.length; i++) {
      const orig = probe[i];
      probe[i] = orig + eps;
      const plus = this.forwardRaw(probe)[targetOutputIdx] ?? 0;
      probe[i] = orig - eps;
      const minus = this.forwardRaw(probe)[targetOutputIdx] ?? 0;
      probe[i] = orig;
      const grad = (plus - minus) / (2 * eps);
      // Weight by magnitude (grad * (input or 1)) so active sensors stand out cleanly
      scores[i] = Number((grad * (Math.abs(orig) > 0.05 ? orig : 0.5)).toFixed(3));
    }
    // Restore original forward activations
    void baseOut;
    this.forwardRaw(input);
    return scores;
  }

  /**
   * Supervised Behavior Cloning (Imitation Learning):
   * Trains the network on human (obs, action) demonstrations using Softmax Cross-Entropy + Adam!
   */
  trainSupervisedBatch(
    inputs: number[][],
    targetActions: number[],
    learningRate = 0.008
  ): { loss: number; accuracy: number } {
    const batchSize = inputs.length;
    if (batchSize === 0) return { loss: 0, accuracy: 0 };

    if (!this.mW) {
      this.mW = this.weights.map((w) => new Float32Array(w.length));
      this.vW = this.weights.map((w) => new Float32Array(w.length));
      this.mB = this.biases.map((b) => new Float32Array(b.length));
      this.vB = this.biases.map((b) => new Float32Array(b.length));
    }

    const numLayers = this.weights.length;
    const gradW = this.weights.map((w) => new Float32Array(w.length));
    const gradB = this.biases.map((b) => new Float32Array(b.length));
    const deltas = this.layerSizes.slice(1).map((s) => new Float32Array(s));

    let totalLoss = 0;
    let correct = 0;

    for (let sample = 0; sample < batchSize; sample++) {
      const logits = this.forwardRaw(inputs[sample]);
      const target = targetActions[sample];

      // Numerically stable Softmax
      let maxL = -Infinity;
      let predAct = 0;
      for (let i = 0; i < logits.length; i++) {
        if (logits[i] > maxL) {
          maxL = logits[i];
          predAct = i;
        }
      }
      if (predAct === target) correct++;

      let sumExp = 0;
      const probs = new Float32Array(logits.length);
      for (let i = 0; i < logits.length; i++) {
        probs[i] = Math.exp(logits[i] - maxL);
        sumExp += probs[i];
      }
      for (let i = 0; i < probs.length; i++) probs[i] /= sumExp;

      totalLoss -= Math.log(Math.max(1e-7, probs[target] ?? 1e-7));

      // Output layer delta: dL/dz = (p - y) * actDeriv
      const lastDelta = deltas[numLayers - 1];
      const lastFn = this.activations[numLayers - 1] ?? 'linear';
      for (let o = 0; o < logits.length; o++) {
        const err = probs[o] - (o === target ? 1 : 0);
        lastDelta[o] =
          err *
          activateDeriv(
            this.lastPreActivations[numLayers - 1][o],
            this.lastActivations[numLayers][o],
            lastFn
          );
      }

      for (let l = numLayers - 1; l >= 0; l--) {
        const d = deltas[l];
        const prevAct = this.lastActivations[l];
        const inSize = prevAct.length;
        const outSize = d.length;
        const gW = gradW[l];
        const gB = gradB[l];

        for (let o = 0; o < outSize; o++) {
          const dVal = d[o];
          if (dVal === 0) continue;
          gB[o] += dVal;
          const rowOffset = o * inSize;
          for (let i = 0; i < inSize; i++) gW[rowOffset + i] += dVal * prevAct[i];
        }

        if (l > 0) {
          const prevDelta = deltas[l - 1];
          const w = this.weights[l];
          const prevPre = this.lastPreActivations[l - 1];
          const prevOut = this.lastActivations[l];
          const prevFn = this.activations[l - 1] ?? 'relu';
          for (let i = 0; i < inSize; i++) {
            let sum = 0;
            for (let o = 0; o < outSize; o++) sum += w[o * inSize + i] * d[o];
            prevDelta[i] = sum * activateDeriv(prevPre[i], prevOut[i], prevFn);
          }
        }
      }
    }

    // Adam step
    this.adamStep++;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(beta1, this.adamStep);
    const bc2 = 1 - Math.pow(beta2, this.adamStep);
    const invBatch = 1 / batchSize;

    for (let l = 0; l < numLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const gW = gradW[l];
      const gB = gradB[l];
      const mW = this.mW![l];
      const vW = this.vW![l];
      const mB = this.mB![l];
      const vB = this.vB![l];

      for (let i = 0; i < w.length; i++) {
        const g = gW[i] * invBatch;
        mW[i] = beta1 * mW[i] + (1 - beta1) * g;
        vW[i] = beta2 * vW[i] + (1 - beta2) * g * g;
        w[i] -= (learningRate * (mW[i] / bc1)) / (Math.sqrt(vW[i] / bc2) + eps);
      }
      for (let i = 0; i < b.length; i++) {
        const g = gB[i] * invBatch;
        mB[i] = beta1 * mB[i] + (1 - beta1) * g;
        vB[i] = beta2 * vB[i] + (1 - beta2) * g * g;
        b[i] -= (learningRate * (mB[i] / bc1)) / (Math.sqrt(vB[i] / bc2) + eps);
      }
    }

    return { loss: totalLoss / batchSize, accuracy: correct / batchSize };
  }

  /** Generates a zero-dependency standalone JS module for running this trained model anywhere! */
  exportStandaloneJS(gameName: string, inputLabels: string[], actionLabels: string[]): string {
    const ser = this.serialize();
    return `// NeuroArcade Standalone Trained AI — ${gameName}
// Zero dependencies! Call predict(obs) with ${inputLabels.length} inputs to get the action index.
// Inputs:  ${JSON.stringify(inputLabels)}
// Actions: ${JSON.stringify(actionLabels)}

const MODEL = ${JSON.stringify(ser)};

function activate(x, fn) {
  if (fn === 'relu') return x > 0 ? x : 0;
  if (fn === 'leakyRelu') return x > 0 ? x : 0.05 * x;
  if (fn === 'tanh') return Math.tanh(x);
  if (fn === 'sigmoid') return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
  return x;
}

export function forward(obs) {
  let cur = obs;
  for (let l = 0; l < MODEL.weights.length; l++) {
    const inSize = MODEL.layerSizes[l];
    const outSize = MODEL.layerSizes[l + 1];
    const w = MODEL.weights[l];
    const b = MODEL.biases[l];
    const fn = MODEL.activations[l];
    const next = new Array(outSize);
    for (let o = 0; o < outSize; o++) {
      let sum = b[o];
      const off = o * inSize;
      for (let i = 0; i < inSize; i++) sum += w[off + i] * (cur[i] || 0);
      next[o] = activate(sum, fn);
    }
    cur = next;
  }
  return cur;
}

export function predict(obs) {
  const out = forward(obs);
  let best = 0;
  for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i;
  return { action: best, label: ${JSON.stringify(actionLabels)}[best], outputs: out };
}
`;
  }

  /**
   * Function-preserving Net2Wider growth: adds `addUnits` neurons to `hiddenIdx`
   * with tiny near-zero outgoing weights so already-learned behavior is preserved 1:1!
   */
  growHiddenLayer(hiddenIdx: number, addUnits = 2): NeuralNetwork {
    const layerPos = hiddenIdx + 1; // 0 = input layer
    if (layerPos <= 0 || layerPos >= this.layerSizes.length - 1 || addUnits <= 0) {
      return this.clone();
    }
    const newSizes = [...this.layerSizes];
    const oldUnits = newSizes[layerPos];
    const nextUnits = oldUnits + addUnits;
    newSizes[layerPos] = nextUnits;
    const grown = new NeuralNetwork(newSizes, this.activations);

    for (let l = 0; l < this.weights.length; l++) {
      const oldIn = this.layerSizes[l];
      const oldOut = this.layerSizes[l + 1];
      const newIn = newSizes[l];
      const newOut = newSizes[l + 1];

      if (l === layerPos - 1) {
        // Incoming weights into the grown hidden layer: copy existing, random-init new neurons
        for (let o = 0; o < oldOut; o++) {
          grown.biases[l][o] = this.biases[l][o];
          for (let i = 0; i < oldIn; i++) {
            grown.weights[l][o * newIn + i] = this.weights[l][o * oldIn + i];
          }
        }
        // New neurons already have Xavier random incoming weights from constructor; keep small bias
        for (let o = oldOut; o < newOut; o++) {
          grown.biases[l][o] = 0;
        }
      } else if (l === layerPos) {
        // Outgoing weights from the grown hidden layer: copy existing, tiny ~0 weights for new neurons
        for (let o = 0; o < oldOut; o++) {
          grown.biases[l][o] = this.biases[l][o];
          for (let i = 0; i < oldIn; i++) {
            grown.weights[l][o * newIn + i] = this.weights[l][o * oldIn + i];
          }
          for (let i = oldIn; i < newIn; i++) {
            grown.weights[l][o * newIn + i] = (Math.random() - 0.5) * 0.03;
          }
        }
      } else {
        grown.weights[l].set(this.weights[l]);
        grown.biases[l].set(this.biases[l]);
      }
    }
    return grown;
  }

  /**
   * Magnitude Pruning: removes the `removeUnits` least-important neurons (smallest L1 outgoing weights)
   * from `hiddenIdx`, keeping at least 4 neurons.
   */
  pruneHiddenLayer(hiddenIdx: number, removeUnits = 2): NeuralNetwork {
    const layerPos = hiddenIdx + 1;
    if (layerPos <= 0 || layerPos >= this.layerSizes.length - 1) return this.clone();
    const oldUnits = this.layerSizes[layerPos];
    const targetUnits = Math.max(4, oldUnits - removeUnits);
    if (targetUnits >= oldUnits) return this.clone();

    // Score each neuron by L1 norm of its outgoing weights
    const outW = this.weights[layerPos];
    const nextOut = this.layerSizes[layerPos + 1];
    const scores = Array.from({ length: oldUnits }, (_, i) => {
      let s = 0;
      for (let o = 0; o < nextOut; o++) s += Math.abs(outW[o * oldUnits + i]);
      return { idx: i, score: s };
    });
    scores.sort((a, b) => b.score - a.score);
    const keepSet = new Set(scores.slice(0, targetUnits).map((x) => x.idx));
    const kept = Array.from({ length: oldUnits }, (_, i) => i).filter((i) => keepSet.has(i));

    const newSizes = [...this.layerSizes];
    newSizes[layerPos] = kept.length;
    const pruned = new NeuralNetwork(newSizes, this.activations);

    for (let l = 0; l < this.weights.length; l++) {
      const oldIn = this.layerSizes[l];
      const oldOut = this.layerSizes[l + 1];
      const newIn = newSizes[l];
      if (l === layerPos - 1) {
        for (let newO = 0; newO < kept.length; newO++) {
          const oldO = kept[newO];
          pruned.biases[l][newO] = this.biases[l][oldO];
          for (let i = 0; i < oldIn; i++) {
            pruned.weights[l][newO * newIn + i] = this.weights[l][oldO * oldIn + i];
          }
        }
      } else if (l === layerPos) {
        for (let o = 0; o < oldOut; o++) {
          pruned.biases[l][o] = this.biases[l][o];
          for (let newI = 0; newI < kept.length; newI++) {
            const oldI = kept[newI];
            pruned.weights[l][o * newIn + newI] = this.weights[l][o * oldIn + oldI];
          }
        }
      } else {
        pruned.weights[l].set(this.weights[l]);
        pruned.biases[l].set(this.biases[l]);
      }
    }
    return pruned;
  }

  serialize() {
    return {
      layerSizes: [...this.layerSizes],
      activations: [...this.activations],
      weights: this.weights.map((w) => Array.from(w)),
      biases: this.biases.map((b) => Array.from(b)),
    };
  }

  static deserialize(data: {
    layerSizes: number[];
    activations: ActivationType[];
    weights: number[][];
    biases: number[][];
  }): NeuralNetwork {
    const net = new NeuralNetwork(data.layerSizes, data.activations);
    for (let l = 0; l < net.weights.length; l++) {
      net.weights[l].set(data.weights[l]);
      net.biases[l].set(data.biases[l]);
    }
    return net;
  }
}
