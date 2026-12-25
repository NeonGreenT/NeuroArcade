import { GameEnvironment, GameStepResult } from '../ai/types';
import { createRng } from './rng';

const GRID = 16;
const DIRS = [
  { x: 0, y: -1 }, // 0: Up
  { x: 1, y: 0 },  // 1: Right
  { x: 0, y: 1 },  // 2: Down
  { x: -1, y: 0 }, // 3: Left
];

export const SNAKE_INPUT_LABELS = [
  'Gefahr Geradeaus',
  'Gefahr Rechts',
  'Gefahr Links',
  'Gefahr 2× Voraus',
  'Apfel Geradeaus',
  'Apfel Rechts',
  'Apfel Links',
  'Apfel Hinten',
  'Apfel Vor/Zurück',
  'Apfel R/L Offset',
  'Freiraum Geradeaus',
  'Freiraum Rechts',
  'Freiraum Links',
  'Schwanz erreichb. G',
  'Schwanz erreichb. R',
  'Schwanz erreichb. L',
];

export const SNAKE_ACTION_LABELS = ['Geradeaus', 'Rechts abbiegen', 'Links abbiegen'];

export class SnakeEnv implements GameEnvironment {
  readonly id = 'snake' as const;
  readonly name = 'Snake';
  readonly inputLabels = SNAKE_INPUT_LABELS;
  readonly actionLabels = SNAKE_ACTION_LABELS;
  readonly width = 320;
  readonly height = 320;

  private rng = createRng(1);
  private snake: { x: number; y: number }[] = [];
  private dir = 1;
  private food = { x: 10, y: 8 };
  private score = 0;
  private done = false;
  private won = false;
  private steps = 0;
  private stepsSinceFood = 0;
  private maxSteps: number | null = null;
  private lastAdjDanger = 0;
  // Pre-allocated typed buffers for zero-GC BFS Flood-Fill & observation
  private blockedBuf = new Uint8Array(GRID * GRID);
  private visitedBuf = new Uint8Array(GRID * GRID);
  private queueBuf = new Int16Array(GRID * GRID);
  private obsBuf: number[] = new Array(16).fill(0);
  private lastFloodTailReach = 0;

  reset(seed = 1, maxSteps: number | null = null): GameStepResult {
    this.maxSteps = maxSteps;
    this.rng = createRng(seed);
    const mid = Math.floor(GRID / 2);
    this.snake = [
      { x: mid, y: mid },
      { x: mid - 1, y: mid },
      { x: mid - 2, y: mid },
    ];
    this.dir = 1;
    this.score = 0;
    this.done = false;
    this.won = false;
    this.steps = 0;
    this.stepsSinceFood = 0;
    this.spawnFood();
    return {
      observation: this.getObservation(),
      done: false,
      score: 0,
      events: {},
    };
  }

  private spawnFood(): boolean {
    if (this.snake.length >= GRID * GRID) return false;
    for (let tries = 0; tries < 200; tries++) {
      const x = Math.floor(this.rng() * GRID);
      const y = Math.floor(this.rng() * GRID);
      if (!this.snake.some((s) => s.x === x && s.y === y)) {
        this.food = { x, y };
        return true;
      }
    }
    // Exact fallback scan when the board is almost completely full
    const occupied = new Uint8Array(GRID * GRID);
    for (let i = 0; i < this.snake.length; i++) {
      const s = this.snake[i];
      if (s.x >= 0 && s.x < GRID && s.y >= 0 && s.y < GRID) {
        occupied[(s.y << 4) | s.x] = 1;
      }
    }
    const free: number[] = [];
    for (let idx = 0; idx < GRID * GRID; idx++) {
      if (!occupied[idx]) free.push(idx);
    }
    if (free.length === 0) return false;
    const pick = free[Math.floor(this.rng() * free.length)];
    this.food = { x: pick & 15, y: pick >> 4 };
    return true;
  }

  private isDanger(x: number, y: number): boolean {
    if (x < 0 || x >= GRID || y < 0 || y >= GRID) return true;
    for (let i = 0; i < this.snake.length - 1; i++) {
      if (this.snake[i].x === x && this.snake[i].y === y) return true;
    }
    return false;
  }

  private distToFood(): number {
    const h = this.snake[0];
    return Math.abs(h.x - this.food.x) + Math.abs(h.y - this.food.y);
  }

  /** O(1) danger lookup using pre-populated blockedBuf */
  private isBlocked(x: number, y: number): boolean {
    if (x < 0 || x >= GRID || y < 0 || y >= GRID) return true;
    return this.blockedBuf[(y << 4) | x] === 1;
  }

  /** Number of blocked cells directly left/right of the snake's head (0, 1, or 2) */
  private countAdjacentDanger(): number {
    const h = this.snake[0];
    const right = DIRS[(this.dir + 1) % 4];
    const left = DIRS[(this.dir + 3) % 4];
    return (
      (this.isBlocked(h.x + right.x, h.y + right.y) ? 1 : 0) +
      (this.isBlocked(h.x + left.x, h.y + left.y) ? 1 : 0)
    );
  }

  /** Rebuilds blocked bitmap once per observation for all 3 flood-fill queries */
  private fillBlockedBuffer(): void {
    const blocked = this.blockedBuf;
    blocked.fill(0);
    for (let i = 0; i < this.snake.length - 1; i++) {
      const seg = this.snake[i];
      if (seg.x >= 0 && seg.x < GRID && seg.y >= 0 && seg.y < GRID) {
        blocked[(seg.y << 4) | seg.x] = 1;
      }
    }
  }

  /** Fast zero-allocation BFS flood-fill using pre-populated blockedBuf + tail reachability check */
  private floodFillRatio(sx: number, sy: number, totalFree: number, tailIdx: number): number {
    this.lastFloodTailReach = 0;
    if (sx < 0 || sx >= GRID || sy < 0 || sy >= GRID) return 0;
    const blocked = this.blockedBuf;
    const startIdx = (sy << 4) | sx;
    if (blocked[startIdx]) return 0;

    const visited = this.visitedBuf;
    const queue = this.queueBuf;
    visited.fill(0);

    let head = 0;
    let tail = 0;
    queue[tail++] = startIdx;
    visited[startIdx] = 1;
    let count = 0;
    let sawTail = startIdx === tailIdx ? 1 : 0;

    while (head < tail) {
      const idx = queue[head++];
      count++;
      if (idx === tailIdx) sawTail = 1;
      const x = idx & 15;
      const y = idx >> 4;

      if (x > 0) {
        const n = idx - 1;
        if (!visited[n] && !blocked[n]) { visited[n] = 1; queue[tail++] = n; }
      }
      if (x < 15) {
        const n = idx + 1;
        if (!visited[n] && !blocked[n]) { visited[n] = 1; queue[tail++] = n; }
      }
      if (y > 0) {
        const n = idx - 16;
        if (!visited[n] && !blocked[n]) { visited[n] = 1; queue[tail++] = n; }
      }
      if (y < 15) {
        const n = idx + 16;
        if (!visited[n] && !blocked[n]) { visited[n] = 1; queue[tail++] = n; }
      }
    }

    this.lastFloodTailReach = sawTail;
    return count >= totalFree ? 1 : count / totalFree;
  }

  step(action: number): GameStepResult {
    if (this.done) {
      return { observation: this.getObservation(), done: true, score: this.score, events: {} };
    }

    const prevDist = this.distToFood();
    // Relative turn: 0=straight, 1=turn right, 2=turn left
    if (action === 1) this.dir = (this.dir + 1) % 4;
    else if (action === 2) this.dir = (this.dir + 3) % 4;

    const head = this.snake[0];
    const next = { x: head.x + DIRS[this.dir].x, y: head.y + DIRS[this.dir].y };
    this.steps++;
    this.stepsSinceFood++;

    const events: Record<string, number | boolean> = {
      ateFood: false,
      died: false,
      starved: false,
      won: false,
      closerToFood: false,
      wallHugging: false,
    };

    if (this.isDanger(next.x, next.y)) {
      this.done = true;
      events.died = true;
      return { observation: this.getObservation(), done: true, score: this.score, events };
    }

    this.snake.unshift(next);
    if (next.x === this.food.x && next.y === this.food.y) {
      this.score++;
      this.stepsSinceFood = 0;
      events.ateFood = true;
      if (!this.spawnFood()) {
        // Perfekter Board-Clear! Alle 256 Felder belegt.
        this.done = true;
        this.won = true;
        events.won = true;
        return { observation: this.getObservation(), done: true, score: this.score, events };
      }
    } else {
      this.snake.pop();
      const newDist = this.distToFood();
      events.closerToFood = newDist < prevDist;
    }

    this.fillBlockedBuffer();
    this.lastAdjDanger = this.countAdjacentDanger();
    events.wallHugging = this.lastAdjDanger >= 1;

    const maxIdle = 120 + this.score * 16;
    if (this.stepsSinceFood > maxIdle) {
      this.done = true;
      events.starved = true;
    } else if (this.maxSteps && this.steps >= this.maxSteps) {
      this.done = true;
    }

    return {
      observation: this.getObservation(),
      done: this.done,
      score: this.score,
      events,
    };
  }

  getObservation(): number[] {
    const h = this.snake[0];
    const straight = DIRS[this.dir];
    const right = DIRS[(this.dir + 1) % 4];
    const left = DIRS[(this.dir + 3) % 4];

    // Ego-centric (relative) food vector in snake's own frame of reference!
    const fx = this.food.x - h.x;
    const fy = this.food.y - h.y;
    const forwardDot = fx * straight.x + fy * straight.y;
    const rightDot = fx * right.x + fy * right.y;

    this.fillBlockedBuffer();
    const totalFree = Math.max(1, GRID * GRID - this.snake.length);
    const tailSeg = this.snake[this.snake.length - 1];
    const tailIdx = (tailSeg.y << 4) | tailSeg.x;

    const o = this.obsBuf;
    o[0] = this.isBlocked(h.x + straight.x, h.y + straight.y) ? 1 : 0;
    o[1] = this.isBlocked(h.x + right.x, h.y + right.y) ? 1 : 0;
    o[2] = this.isBlocked(h.x + left.x, h.y + left.y) ? 1 : 0;
    o[3] = this.isBlocked(h.x + straight.x * 2, h.y + straight.y * 2) ? 1 : 0;
    o[4] = forwardDot > 0 ? 1 : 0;
    o[5] = rightDot > 0 ? 1 : 0;
    o[6] = rightDot < 0 ? 1 : 0;
    o[7] = forwardDot < 0 ? 1 : 0;
    o[8] = Math.max(-1, Math.min(1, forwardDot / GRID));
    o[9] = Math.max(-1, Math.min(1, rightDot / GRID));
    o[10] = this.floodFillRatio(h.x + straight.x, h.y + straight.y, totalFree, tailIdx);
    o[13] = this.lastFloodTailReach;
    o[11] = this.floodFillRatio(h.x + right.x, h.y + right.y, totalFree, tailIdx);
    o[14] = this.lastFloodTailReach;
    o[12] = this.floodFillRatio(h.x + left.x, h.y + left.y, totalFree, tailIdx);
    o[15] = this.lastFloodTailReach;
    return o;
  }

  getStateSummary(): Record<string, number | boolean> {
    return {
      score: this.score,
      steps: this.steps,
      distToFood: this.distToFood(),
      length: this.snake.length,
      adjacentDanger: this.lastAdjDanger,
      wallHugging: this.lastAdjDanger >= 1,
      won: this.won,
      done: this.done,
    };
  }

  getScore(): number {
    return this.score;
  }

  isDone(): boolean {
    return this.done;
  }

  mapKeyToAction(_pressed: Set<string>, lastKey: string | null): number | null {
    if (!lastKey) return 0;
    const targetMap: Record<string, number> = {
      ArrowUp: 0,
      w: 0,
      ArrowRight: 1,
      d: 1,
      ArrowDown: 2,
      s: 2,
      ArrowLeft: 3,
      a: 3,
    };
    const desired = targetMap[lastKey];
    if (desired === undefined) return 0;
    if (desired === (this.dir + 1) % 4) return 1;
    if (desired === (this.dir + 3) % 4) return 2;
    return 0;
  }

  render(ctx: CanvasRenderingContext2D, w: number, h: number, compact = false): void {
    ctx.fillStyle = '#070c18';
    ctx.fillRect(0, 0, w, h);

    const cell = Math.min(w, h) / GRID;
    const ox = (w - cell * GRID) / 2;
    const oy = (h - cell * GRID) / 2;

    if (!compact) {
      ctx.strokeStyle = 'rgba(30, 41, 59, 0.45)';
      ctx.lineWidth = 1;
      for (let i = 0; i <= GRID; i++) {
        ctx.beginPath();
        ctx.moveTo(ox + i * cell, oy);
        ctx.lineTo(ox + i * cell, oy + GRID * cell);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(ox, oy + i * cell);
        ctx.lineTo(ox + GRID * cell, oy + i * cell);
        ctx.stroke();
      }
    }

    // Food with neon pulse (hide once the entire board is cleared!)
    if (!this.won) {
      ctx.fillStyle = '#fb7185';
      ctx.shadowColor = '#f43f5e';
      ctx.shadowBlur = compact ? 4 : 10;
      ctx.beginPath();
      ctx.arc(
        ox + (this.food.x + 0.5) * cell,
        oy + (this.food.y + 0.5) * cell,
        cell * 0.36,
        0,
        Math.PI * 2
      );
      ctx.fill();
      ctx.shadowBlur = 0;
    }

    // Snake body
    for (let i = this.snake.length - 1; i >= 0; i--) {
      const seg = this.snake[i];
      const t = 1 - i / Math.max(1, this.snake.length);
      ctx.fillStyle = i === 0 ? '#22d3ee' : `rgba(16, 185, 129, ${0.4 + 0.6 * t})`;
      const pad = Math.max(1, cell * 0.1);
      ctx.fillRect(
        ox + seg.x * cell + pad,
        oy + seg.y * cell + pad,
        cell - pad * 2,
        cell - pad * 2
      );
    }

    if (this.done) {
      if (this.won) {
        ctx.fillStyle = 'rgba(16, 185, 129, 0.24)';
        ctx.fillRect(0, 0, w, h);
        if (!compact) {
          ctx.fillStyle = 'rgba(2, 6, 23, 0.78)';
          ctx.fillRect(w / 2 - 76, h / 2 - 20, 152, 40);
          ctx.strokeStyle = '#10b981';
          ctx.lineWidth = 2;
          ctx.strokeRect(w / 2 - 76, h / 2 - 20, 152, 40);
          ctx.fillStyle = '#6ee7b7';
          ctx.font = 'bold 16px JetBrains Mono, monospace';
          ctx.textAlign = 'center';
          ctx.fillText('BOARD CLEAR!', w / 2, h / 2 + 6);
          ctx.textAlign = 'start';
        }
      } else {
        ctx.fillStyle = 'rgba(244, 63, 94, 0.18)';
        ctx.fillRect(0, 0, w, h);
      }
    }
  }
}
