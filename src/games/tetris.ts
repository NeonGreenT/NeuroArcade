import { GameEnvironment, GameStepResult } from '../ai/types';
import { createRng } from './rng';

const COLS = 10;
const ROWS = 18;

const SHAPES: number[][][] = [
  [[1, 1, 1, 1]], // I
  [
    [1, 1],
    [1, 1],
  ], // O
  [
    [0, 1, 0],
    [1, 1, 1],
  ], // T
  [
    [0, 1, 1],
    [1, 1, 0],
  ], // S
  [
    [1, 1, 0],
    [0, 1, 1],
  ], // Z
  [
    [1, 0, 0],
    [1, 1, 1],
  ], // J
  [
    [0, 0, 1],
    [1, 1, 1],
  ], // L
];

const COLORS = ['#22d3ee', '#facc15', '#c084fc', '#34d399', '#fb7185', '#60a5fa', '#fb923c'];

export const TETRIS_INPUT_LABELS = [
  'Stein-Typ',
  'Nächster Stein',
  'Stein X',
  'Stein Y',
  'Rotation',
  'Gesamthöhe',
  'Löcher',
  'Unebenheit',
  'Spalte 0–1',
  'Spalte 2–3',
  'Spalte 4–5',
  'Spalte 6–7',
  'Spalte 8–9',
];

export const TETRIS_ACTION_LABELS = ['Links', 'Rechts', 'Drehen', 'Drop', 'Warten'];

function rotateMatrix(m: number[][]): number[][] {
  const rows = m.length;
  const cols = m[0].length;
  const out: number[][] = Array.from({ length: cols }, () => Array(rows).fill(0));
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      out[c][rows - 1 - r] = m[r][c];
    }
  }
  return out;
}

export class TetrisEnv implements GameEnvironment {
  readonly id = 'tetris' as const;
  readonly name = 'Tetris';
  readonly inputLabels = TETRIS_INPUT_LABELS;
  readonly actionLabels = TETRIS_ACTION_LABELS;
  readonly width = 220;
  readonly height = 360;

  private rng = createRng(1);
  private board: number[][] = [];
  private pieceType = 0;
  private nextPieceType = 0;
  private pieceShape: number[][] = [];
  private pieceX = 3;
  private pieceY = 0;
  private pieceRot = 0;
  private score = 0;
  private lines = 0;
  private piecesPlaced = 0;
  private done = false;
  private steps = 0;
  private gravityTick = 0;
  private maxSteps: number | null = null;
  private afterstatePlacements: { shape: number[][]; x: number; y: number; rot: number }[] = [];

  reset(seed = 1, maxSteps: number | null = null): GameStepResult {
    this.maxSteps = maxSteps;
    this.rng = createRng(seed);
    this.board = Array.from({ length: ROWS }, () => Array(COLS).fill(0));
    this.score = 0;
    this.lines = 0;
    this.piecesPlaced = 0;
    this.done = false;
    this.steps = 0;
    this.gravityTick = 0;
    this.nextPieceType = Math.floor(this.rng() * SHAPES.length);
    this.spawnPiece();
    return { observation: this.getObservation(), done: false, score: 0, events: {} };
  }

  private spawnPiece(): void {
    this.pieceType = this.nextPieceType;
    this.nextPieceType = Math.floor(this.rng() * SHAPES.length);
    this.pieceShape = SHAPES[this.pieceType].map((r) => [...r]);
    this.pieceRot = 0;
    this.pieceX = Math.floor((COLS - this.pieceShape[0].length) / 2);
    this.pieceY = 0;
    if (this.collides(this.pieceShape, this.pieceX, this.pieceY)) {
      this.done = true;
    }
  }

  private collides(shape: number[][], px: number, py: number): boolean {
    for (let r = 0; r < shape.length; r++) {
      for (let c = 0; c < shape[r].length; c++) {
        if (!shape[r][c]) continue;
        const x = px + c;
        const y = py + r;
        if (x < 0 || x >= COLS || y >= ROWS) return true;
        if (y >= 0 && this.board[y][x] !== 0) return true;
      }
    }
    return false;
  }

  private lockPiece(): number {
    for (let r = 0; r < this.pieceShape.length; r++) {
      for (let c = 0; c < this.pieceShape[r].length; c++) {
        if (!this.pieceShape[r][c]) continue;
        const y = this.pieceY + r;
        const x = this.pieceX + c;
        if (y >= 0 && y < ROWS && x >= 0 && x < COLS) {
          this.board[y][x] = this.pieceType + 1;
        }
      }
    }
    this.piecesPlaced++;
    let cleared = 0;
    for (let r = ROWS - 1; r >= 0; r--) {
      if (this.board[r].every((v) => v !== 0)) {
        this.board.splice(r, 1);
        this.board.unshift(Array(COLS).fill(0));
        cleared++;
        r++;
      }
    }
    if (cleared > 0) {
      this.lines += cleared;
      this.score += cleared * cleared * 100;
    } else {
      this.score += 5;
    }
    this.spawnPiece();
    return cleared;
  }

  private computeBoardStatsFor(board: number[][]): {
    heights: number[];
    aggHeight: number;
    holes: number;
    bumpiness: number;
  } {
    const heights = Array(COLS).fill(0);
    let holes = 0;
    for (let c = 0; c < COLS; c++) {
      let seenBlock = false;
      for (let r = 0; r < ROWS; r++) {
        if (board[r][c] !== 0) {
          if (!seenBlock) {
            heights[c] = ROWS - r;
            seenBlock = true;
          }
        } else if (seenBlock) {
          holes++;
        }
      }
    }
    let aggHeight = 0;
    let bumpiness = 0;
    for (let c = 0; c < COLS; c++) {
      aggHeight += heights[c];
      if (c > 0) bumpiness += Math.abs(heights[c] - heights[c - 1]);
    }
    return { heights, aggHeight, holes, bumpiness };
  }

  private computeBoardStats() {
    return this.computeBoardStatsFor(this.board);
  }

  /**
   * Generates all unique legal landing placements (Afterstates) for the current piece
   * and returns the 13-feature board observation vector for each candidate placement!
   */
  getAfterstates(): number[][] {
    this.afterstatePlacements = [];
    if (this.done) return [];

    const seenShapes = new Set<string>();
    const results: number[][] = [];
    let shape = SHAPES[this.pieceType].map((r) => [...r]);

    for (let rot = 0; rot < 4; rot++) {
      const key = shape.map((r) => r.join('')).join('|');
      if (!seenShapes.has(key)) {
        seenShapes.add(key);
        const maxX = COLS - shape[0].length;
        for (let x = 0; x <= maxX; x++) {
          if (this.collides(shape, x, 0)) continue;
          let y = 0;
          while (!this.collides(shape, x, y + 1)) y++;

          // Simulate placing piece on temporary board copy & clearing full lines
          const tmp = this.board.map((row) => [...row]);
          for (let r = 0; r < shape.length; r++) {
            for (let c = 0; c < shape[r].length; c++) {
              if (shape[r][c] && y + r >= 0 && y + r < ROWS) {
                tmp[y + r][x + c] = this.pieceType + 1;
              }
            }
          }
          let cleared = 0;
          for (let r = ROWS - 1; r >= 0; r--) {
            if (tmp[r].every((v) => v !== 0)) {
              tmp.splice(r, 1);
              tmp.unshift(Array(COLS).fill(0));
              cleared++;
              r++;
            }
          }

          const { heights, aggHeight, holes, bumpiness } = this.computeBoardStatsFor(tmp);
          const pairAvg = (a: number, b: number) => (heights[a] + heights[b]) / (2 * ROWS);
          this.afterstatePlacements.push({ shape, x, y, rot });
          results.push([
            cleared / 4,
            this.nextPieceType / 6,
            x / COLS,
            y / ROWS,
            rot / 3,
            aggHeight / (COLS * ROWS),
            Math.min(1, holes / 30),
            Math.min(1, bumpiness / 40),
            pairAvg(0, 1),
            pairAvg(2, 3),
            pairAvg(4, 5),
            pairAvg(6, 7),
            pairAvg(8, 9),
          ]);
        }
      }
      shape = rotateMatrix(shape);
    }
    return results;
  }

  /** Directly executes the chosen Afterstate placement (1 step = 1 placed tetromino!) */
  stepAfterstate(choiceIdx: number): GameStepResult {
    if (this.done) {
      return { observation: this.getObservation(), done: true, score: this.score, events: {} };
    }
    if (this.afterstatePlacements.length === 0) this.getAfterstates();
    const p = this.afterstatePlacements[choiceIdx] ?? this.afterstatePlacements[0];
    this.steps++;
    const events: Record<string, number | boolean> = {
      linesCleared: 0,
      placed: false,
      died: false,
    };
    if (!p) {
      this.done = true;
      events.died = true;
      return { observation: this.getObservation(), done: true, score: this.score, events };
    }
    this.pieceShape = p.shape;
    this.pieceX = p.x;
    this.pieceY = p.y;
    this.pieceRot = p.rot;
    events.linesCleared = this.lockPiece();
    events.placed = true;
    if (this.done) events.died = true;
    if (this.maxSteps && this.steps >= this.maxSteps) this.done = true;

    return {
      observation: this.getObservation(),
      done: this.done,
      score: this.score,
      events,
    };
  }

  step(action: number): GameStepResult {
    if (this.done) {
      return { observation: this.getObservation(), done: true, score: this.score, events: {} };
    }

    this.steps++;
    const events: Record<string, number | boolean> = {
      linesCleared: 0,
      placed: false,
      died: false,
    };

    if (action === 0 && !this.collides(this.pieceShape, this.pieceX - 1, this.pieceY)) {
      this.pieceX--;
    } else if (action === 1 && !this.collides(this.pieceShape, this.pieceX + 1, this.pieceY)) {
      this.pieceX++;
    } else if (action === 2) {
      const rot = rotateMatrix(this.pieceShape);
      if (!this.collides(rot, this.pieceX, this.pieceY)) {
        this.pieceShape = rot;
        this.pieceRot = (this.pieceRot + 1) % 4;
      }
    } else if (action === 3) {
      // Hard drop
      while (!this.collides(this.pieceShape, this.pieceX, this.pieceY + 1)) {
        this.pieceY++;
      }
      events.linesCleared = this.lockPiece();
      events.placed = true;
    }

    // Gravity every 2 steps
    this.gravityTick++;
    if (!events.placed && this.gravityTick >= 2) {
      this.gravityTick = 0;
      if (!this.collides(this.pieceShape, this.pieceX, this.pieceY + 1)) {
        this.pieceY++;
      } else {
        events.linesCleared = this.lockPiece();
        events.placed = true;
      }
    }

    if (this.done) events.died = true;
    if (this.maxSteps && this.steps >= this.maxSteps) this.done = true;

    return {
      observation: this.getObservation(),
      done: this.done,
      score: this.score,
      events,
    };
  }

  getObservation(): number[] {
    const { heights, aggHeight, holes, bumpiness } = this.computeBoardStats();
    const pairAvg = (a: number, b: number) => (heights[a] + heights[b]) / (2 * ROWS);
    return [
      this.pieceType / 6,
      this.nextPieceType / 6,
      this.pieceX / COLS,
      this.pieceY / ROWS,
      this.pieceRot / 3,
      aggHeight / (COLS * ROWS),
      Math.min(1, holes / 30),
      Math.min(1, bumpiness / 40),
      pairAvg(0, 1),
      pairAvg(2, 3),
      pairAvg(4, 5),
      pairAvg(6, 7),
      pairAvg(8, 9),
    ];
  }

  getStateSummary(): Record<string, number | boolean> {
    const { aggHeight, holes, bumpiness } = this.computeBoardStats();
    return {
      score: this.score,
      lines: this.lines,
      piecesPlaced: this.piecesPlaced,
      aggHeight,
      holes,
      bumpiness,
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
    if (lastKey === 'ArrowLeft' || lastKey === 'a') return 0;
    if (lastKey === 'ArrowRight' || lastKey === 'd') return 1;
    if (lastKey === 'ArrowUp' || lastKey === 'w') return 2;
    if (lastKey === ' ' || lastKey === 'ArrowDown' || lastKey === 's') return 3;
    return 4;
  }

  render(ctx: CanvasRenderingContext2D, w: number, h: number, compact = false): void {
    ctx.fillStyle = '#070c18';
    ctx.fillRect(0, 0, w, h);

    const cell = Math.min(w / COLS, h / ROWS);
    const ox = (w - cell * COLS) / 2;
    const oy = (h - cell * ROWS) / 2;

    // Board frame
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
    ctx.strokeRect(ox, oy, COLS * cell, ROWS * cell);

    // Locked cells
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const v = this.board[r][c];
        if (v !== 0) {
          ctx.fillStyle = COLORS[(v - 1) % COLORS.length];
          ctx.fillRect(ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2);
        }
      }
    }

    // Active piece
    ctx.fillStyle = COLORS[this.pieceType % COLORS.length];
    if (!compact) {
      ctx.shadowColor = COLORS[this.pieceType % COLORS.length];
      ctx.shadowBlur = 8;
    }
    for (let r = 0; r < this.pieceShape.length; r++) {
      for (let c = 0; c < this.pieceShape[r].length; c++) {
        if (!this.pieceShape[r][c]) continue;
        const x = this.pieceX + c;
        const y = this.pieceY + r;
        if (y >= 0) {
          ctx.fillRect(ox + x * cell + 1, oy + y * cell + 1, cell - 2, cell - 2);
        }
      }
    }
    ctx.shadowBlur = 0;

    if (this.done) {
      ctx.fillStyle = 'rgba(244, 63, 94, 0.18)';
      ctx.fillRect(0, 0, w, h);
    }
  }
}
