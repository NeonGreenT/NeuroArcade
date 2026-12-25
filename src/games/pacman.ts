import { GameEnvironment, GameStepResult } from '../ai/types';
import { createRng } from './rng';

// 15x15 symmetric arcade maze: # = wall, . = pellet, o = power pellet, ' ' = empty
const MAZE_TEMPLATE = [
  '###############',
  '#o.....#.....o#',
  '#.##.#.#.#.##.#',
  '#.............#',
  '#.##.#...#.##.#',
  '#....#...#....#',
  '####.# # #.####',
  '#....     ....#',
  '####.#####.####',
  '#......#......#',
  '#.##.#.#.#.##.#',
  '#..#.......#..#',
  '##.#.#.#.#.#.##',
  '#o.....#.....o#',
  '###############',
];

const ROWS = MAZE_TEMPLATE.length;
const COLS = MAZE_TEMPLATE[0].length;
const DIRS = [
  { x: 0, y: -1 }, // 0: Up
  { x: 1, y: 0 },  // 1: Right
  { x: 0, y: 1 },  // 2: Down
  { x: -1, y: 0 }, // 3: Left
];

export const PACMAN_INPUT_LABELS = [
  'Wand Oben',
  'Wand Rechts',
  'Wand Unten',
  'Wand Links',
  'BFS Pellet Oben',
  'BFS Pellet Rechts',
  'BFS Pellet Unten',
  'BFS Pellet Links',
  'Geist #1 DX',
  'Geist #1 DY',
  'Geist #1 Distanz',
  'Geist #2 DX',
  'Geist #2 DY',
  'Power-Modus',
];

export const PACMAN_ACTION_LABELS = ['Oben', 'Rechts', 'Unten', 'Links'];

interface Ghost {
  x: number;
  y: number;
  dir: number;
  color: string;
}

export class PacmanEnv implements GameEnvironment {
  readonly id = 'pacman' as const;
  readonly name = 'Pac-Man';
  readonly inputLabels = PACMAN_INPUT_LABELS;
  readonly actionLabels = PACMAN_ACTION_LABELS;
  readonly width = 320;
  readonly height = 320;

  private rng = createRng(1);
  private grid: string[][] = [];
  private px = 7;
  private py = 11;
  private pDir = 1;
  private ghosts: Ghost[] = [];
  private powerTimer = 0;
  private score = 0;
  private pelletsLeft = 0;
  private steps = 0;
  private idleSteps = 0;
  private done = false;
  private maxSteps: number | null = null;
  // Zero-alloc BFS buffers for shortest corridor path to nearest pellet
  private bfsVisited = new Uint8Array(ROWS * COLS);
  private bfsQueue = new Int16Array(ROWS * COLS);
  private bfsFirstDir = new Int8Array(ROWS * COLS);
  private obsBuf: number[] = new Array(14).fill(0);

  reset(seed = 1, maxSteps: number | null = null): GameStepResult {
    this.maxSteps = maxSteps;
    this.rng = createRng(seed);
    this.grid = MAZE_TEMPLATE.map((row) => row.split(''));
    this.pelletsLeft = 0;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (this.grid[r][c] === '.' || this.grid[r][c] === 'o') this.pelletsLeft++;
      }
    }
    this.px = 7;
    this.py = 11;
    this.pDir = 1;
    this.ghosts = [
      { x: 6, y: 7, dir: 3, color: '#fb7185' },
      { x: 7, y: 7, dir: 0, color: '#38bdf8' },
      { x: 8, y: 7, dir: 1, color: '#fb923c' },
    ];
    this.powerTimer = 0;
    this.score = 0;
    this.steps = 0;
    this.idleSteps = 0;
    this.done = false;
    return { observation: this.getObservation(), done: false, score: 0, events: {} };
  }

  private isWall(x: number, y: number): boolean {
    if (x < 0 || x >= COLS || y < 0 || y >= ROWS) return true;
    return this.grid[y][x] === '#';
  }

  /** Zero-alloc BFS along real corridors returning first-step direction (0..3) toward nearest pellet */
  private bfsPelletDir(): { dir: number; dist: number } {
    const visited = this.bfsVisited;
    const queue = this.bfsQueue;
    const firstDir = this.bfsFirstDir;
    visited.fill(0);

    const startIdx = this.py * COLS + this.px;
    visited[startIdx] = 1;
    let head = 0;
    let tail = 0;

    for (let d = 0; d < 4; d++) {
      const nx = this.px + DIRS[d].x;
      const ny = this.py + DIRS[d].y;
      if (!this.isWall(nx, ny)) {
        const idx = ny * COLS + nx;
        visited[idx] = 1;
        firstDir[idx] = d;
        queue[tail++] = idx;
      }
    }

    let steps = 1;
    let levelEnd = tail;
    while (head < tail) {
      const idx = queue[head++];
      const x = idx % COLS;
      const y = (idx - x) / COLS;
      const ch = this.grid[y][x];
      if (ch === '.' || ch === 'o') {
        return { dir: firstDir[idx], dist: steps };
      }
      for (let d = 0; d < 4; d++) {
        const nx = x + DIRS[d].x;
        const ny = y + DIRS[d].y;
        if (!this.isWall(nx, ny)) {
          const nIdx = ny * COLS + nx;
          if (!visited[nIdx]) {
            visited[nIdx] = 1;
            firstDir[nIdx] = firstDir[idx];
            queue[tail++] = nIdx;
          }
        }
      }
      if (head === levelEnd) {
        steps++;
        levelEnd = tail;
      }
    }
    return { dir: -1, dist: 99 };
  }

  private twoNearestGhosts(): {
    g1: { dx: number; dy: number; dist: number };
    g2: { dx: number; dy: number; dist: number };
  } {
    const list = this.ghosts
      .map((g) => ({
        dx: (g.x - this.px) / COLS,
        dy: (g.y - this.py) / ROWS,
        dist: Math.abs(g.x - this.px) + Math.abs(g.y - this.py),
      }))
      .sort((a, b) => a.dist - b.dist);
    return {
      g1: list[0] ?? { dx: 0, dy: 0, dist: 12 },
      g2: list[1] ?? { dx: 0, dy: 0, dist: 12 },
    };
  }

  /** Zero-alloc BFS along real corridors returning first-step direction (0..3) from (sx,sy) toward (tx,ty) */
  private bfsDirToward(sx: number, sy: number, tx: number, ty: number, forbidDir = -1): number {
    const visited = this.bfsVisited;
    const queue = this.bfsQueue;
    const firstDir = this.bfsFirstDir;
    visited.fill(0);

    const startIdx = sy * COLS + sx;
    visited[startIdx] = 1;
    let head = 0;
    let tail = 0;

    for (let d = 0; d < 4; d++) {
      if (d === forbidDir) continue;
      const nx = sx + DIRS[d].x;
      const ny = sy + DIRS[d].y;
      if (!this.isWall(nx, ny)) {
        if (nx === tx && ny === ty) return d;
        const idx = ny * COLS + nx;
        visited[idx] = 1;
        firstDir[idx] = d;
        queue[tail++] = idx;
      }
    }

    while (head < tail) {
      const idx = queue[head++];
      const x = idx % COLS;
      const y = (idx - x) / COLS;
      for (let d = 0; d < 4; d++) {
        const nx = x + DIRS[d].x;
        const ny = y + DIRS[d].y;
        if (!this.isWall(nx, ny)) {
          if (nx === tx && ny === ty) return firstDir[idx];
          const nIdx = ny * COLS + nx;
          if (!visited[nIdx]) {
            visited[nIdx] = 1;
            firstDir[nIdx] = firstDir[idx];
            queue[tail++] = nIdx;
          }
        }
      }
    }
    return -1;
  }

  private checkGhostCollisions(events: Record<string, number | boolean>): void {
    for (const g of this.ghosts) {
      if (g.x === this.px && g.y === this.py) {
        if (this.powerTimer > 0) {
          this.score += 100;
          g.x = 7;
          g.y = 7;
          events.ateGhost = true;
        } else {
          this.done = true;
          events.died = true;
          return;
        }
      }
    }
  }

  step(action: number): GameStepResult {
    if (this.done) {
      return { observation: this.getObservation(), done: true, score: this.score, events: {} };
    }

    this.steps++;
    this.idleSteps++;
    if (this.powerTimer > 0) this.powerTimer--;

    const events: Record<string, number | boolean> = {
      atePellet: false,
      atePower: false,
      ateGhost: false,
      hitWall: false,
      died: false,
      won: false,
    };

    const d = DIRS[action % 4];
    if (!this.isWall(this.px + d.x, this.py + d.y)) {
      this.px += d.x;
      this.py += d.y;
      this.pDir = action % 4;
    } else {
      events.hitWall = true;
    }

    // Collect pellets
    const cell = this.grid[this.py][this.px];
    if (cell === '.') {
      this.grid[this.py][this.px] = ' ';
      this.score += 10;
      this.pelletsLeft--;
      this.idleSteps = 0;
      events.atePellet = true;
    } else if (cell === 'o') {
      this.grid[this.py][this.px] = ' ';
      this.score += 50;
      this.pelletsLeft--;
      this.powerTimer = 38;
      this.idleSteps = 0;
      events.atePower = true;
    }

    // Check collisions IMMEDIATELY after Pac-Man moves so Pac-Man & ghosts can NEVER pass through each other!
    this.checkGhostCollisions(events);
    if (this.done) {
      return { observation: this.getObservation(), done: true, score: this.score, events };
    }

    // Ghosts move every 2nd step normally, or every 3rd step while frightened (so Pac-Man can hunt & eat them!)
    const ghostMoveInterval = this.powerTimer > 0 ? 3 : 2;
    if (this.steps % ghostMoveInterval === 0) {
      for (let gi = 0; gi < this.ghosts.length; gi++) {
        const g = this.ghosts[gi];
        const reverseDir = (g.dir + 2) % 4;
        const validDirs: number[] = [];
        for (let di = 0; di < 4; di++) {
          if (!this.isWall(g.x + DIRS[di].x, g.y + DIRS[di].y)) {
            validDirs.push(di);
          }
        }
        if (validDirs.length > 0) {
          // Arcade rule: avoid instant 180° back-and-forth jitter unless dead-end
          const forwardDirs = validDirs.length > 1 ? validDirs.filter((di) => di !== reverseDir) : validDirs;
          let chosen = forwardDirs[Math.floor(this.rng() * forwardDirs.length)];

          if (this.powerTimer > 0) {
            // Flee away from Pac-Man
            let bestDist = -Infinity;
            for (const di of forwardDirs) {
              const nx = g.x + DIRS[di].x;
              const ny = g.y + DIRS[di].y;
              const dist = Math.abs(nx - this.px) + Math.abs(ny - this.py);
              if (dist > bestDist) {
                bestDist = dist;
                chosen = di;
              }
            }
          } else {
            // Active corridor BFS chase! Red ghost (gi=0) chases aggressively (88%), others 72%
            const chaseProb = gi === 0 ? 0.88 : 0.72;
            if (this.rng() < chaseProb) {
              const bfsDir = this.bfsDirToward(
                g.x,
                g.y,
                this.px,
                this.py,
                validDirs.length > 1 ? reverseDir : -1
              );
              if (bfsDir !== -1) chosen = bfsDir;
            }
          }
          g.dir = chosen;
          g.x += DIRS[chosen].x;
          g.y += DIRS[chosen].y;
        }
      }
      // Check collisions again after ghosts move
      this.checkGhostCollisions(events);
    }

    if (this.pelletsLeft <= 0) {
      this.score += 300;
      this.done = true;
      events.won = true;
    }

    if (this.idleSteps > 240 || (this.maxSteps && this.steps >= this.maxSteps)) {
      this.done = true;
    }

    return { observation: this.getObservation(), done: this.done, score: this.score, events };
  }

  getObservation(): number[] {
    const pel = this.bfsPelletDir();
    const { g1, g2 } = this.twoNearestGhosts();
    const o = this.obsBuf;
    o[0] = this.isWall(this.px, this.py - 1) ? 1 : 0;
    o[1] = this.isWall(this.px + 1, this.py) ? 1 : 0;
    o[2] = this.isWall(this.px, this.py + 1) ? 1 : 0;
    o[3] = this.isWall(this.px - 1, this.py) ? 1 : 0;
    o[4] = pel.dir === 0 ? 1 : 0;
    o[5] = pel.dir === 1 ? 1 : 0;
    o[6] = pel.dir === 2 ? 1 : 0;
    o[7] = pel.dir === 3 ? 1 : 0;
    o[8] = g1.dx;
    o[9] = g1.dy;
    o[10] = Math.min(1, g1.dist / 12);
    o[11] = g2.dx;
    o[12] = g2.dy;
    o[13] = this.powerTimer > 0 ? 1 : 0;
    return o;
  }

  getStateSummary(): Record<string, number | boolean> {
    return {
      score: this.score,
      pelletsLeft: this.pelletsLeft,
      powerMode: this.powerTimer > 0,
      ghostDist: this.twoNearestGhosts().g1.dist,
      pelletDist: this.bfsPelletDir().dist,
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
    if (lastKey === 'ArrowUp' || lastKey === 'w') return 0;
    if (lastKey === 'ArrowRight' || lastKey === 'd') return 1;
    if (lastKey === 'ArrowDown' || lastKey === 's') return 2;
    if (lastKey === 'ArrowLeft' || lastKey === 'a') return 3;
    return this.pDir;
  }

  render(ctx: CanvasRenderingContext2D, w: number, h: number, compact = false): void {
    ctx.fillStyle = '#060a14';
    ctx.fillRect(0, 0, w, h);

    const cell = Math.min(w / COLS, h / ROWS);
    const ox = (w - cell * COLS) / 2;
    const oy = (h - cell * ROWS) / 2;

    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const ch = this.grid[r][c];
        const x = ox + c * cell;
        const y = oy + r * cell;
        if (ch === '#') {
          ctx.fillStyle = '#1e3a8a';
          ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
          if (!compact) {
            ctx.strokeStyle = '#3b82f6';
            ctx.lineWidth = 0.7;
            ctx.strokeRect(x + 1.5, y + 1.5, cell - 3, cell - 3);
          }
        } else if (ch === '.') {
          ctx.fillStyle = '#fde68a';
          ctx.beginPath();
          ctx.arc(x + cell / 2, y + cell / 2, Math.max(1.5, cell * 0.13), 0, Math.PI * 2);
          ctx.fill();
        } else if (ch === 'o') {
          ctx.fillStyle = '#f59e0b';
          ctx.beginPath();
          ctx.arc(x + cell / 2, y + cell / 2, Math.max(2.5, cell * 0.28), 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Pac-Man
    const pcx = ox + (this.px + 0.5) * cell;
    const pcy = oy + (this.py + 0.5) * cell;
    const mouth = (this.steps % 2 === 0 ? 0.28 : 0.08) * Math.PI;
    const rotMap = [-Math.PI / 2, 0, Math.PI / 2, Math.PI];
    const ang = rotMap[this.pDir] ?? 0;
    ctx.fillStyle = '#facc15';
    ctx.beginPath();
    ctx.moveTo(pcx, pcy);
    ctx.arc(pcx, pcy, cell * 0.42, ang + mouth, ang + Math.PI * 2 - mouth);
    ctx.closePath();
    ctx.fill();

    // Ghosts
    for (const g of this.ghosts) {
      const gx = ox + (g.x + 0.5) * cell;
      const gy = oy + (g.y + 0.5) * cell;
      ctx.fillStyle = this.powerTimer > 0 ? '#6366f1' : g.color;
      ctx.beginPath();
      ctx.arc(gx, gy, cell * 0.38, Math.PI, 0);
      ctx.lineTo(gx + cell * 0.38, gy + cell * 0.35);
      ctx.lineTo(gx - cell * 0.38, gy + cell * 0.35);
      ctx.closePath();
      ctx.fill();
    }

    if (this.done) {
      ctx.fillStyle = this.pelletsLeft <= 0 ? 'rgba(16, 185, 129, 0.2)' : 'rgba(244, 63, 94, 0.2)';
      ctx.fillRect(0, 0, w, h);
    }
  }
}
