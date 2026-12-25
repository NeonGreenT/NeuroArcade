import { GameEnvironment, GameStepResult } from '../ai/types';
import { createRng } from './rng';

export const BILLIARD_INPUT_LABELS = [
  'Zielwinkel Delta',
  'Cue X',
  'Cue Y',
  'Zielkugel DX',
  'Zielkugel DY',
  'Distanz Kugel',
  'Nächstes Loch DX',
  'Nächstes Loch DY',
  'Kugeln übrig',
];

export const BILLIARD_ACTION_LABELS = [
  'Zielen (Winkel −10°)',
  'Zielen (Winkel +10°)',
  'Stoß (Mittel)',
  'Stoß (Stark)',
  'Direktstoß (Links-Schnitt)',
  'Direktstoß (Gerade)',
  'Direktstoß (Rechts-Schnitt)',
];

interface PoolBall {
  x: number;
  y: number;
  vx: number;
  vy: number;
  color: string;
  potted: boolean;
  isCue?: boolean;
}

const POCKETS = [
  { x: 0.06, y: 0.09 },
  { x: 0.50, y: 0.07 },
  { x: 0.94, y: 0.09 },
  { x: 0.06, y: 0.91 },
  { x: 0.50, y: 0.93 },
  { x: 0.94, y: 0.91 },
];

export class BilliardEnv implements GameEnvironment {
  readonly id = 'billiard' as const;
  readonly name = 'Billard';
  readonly inputLabels = BILLIARD_INPUT_LABELS;
  readonly actionLabels = BILLIARD_ACTION_LABELS;
  readonly width = 360;
  readonly height = 220;

  private rng = createRng(1);
  private balls: PoolBall[] = [];
  private aimAngle = 0;
  private shotsLeft = 12;
  private stepsSinceShot = 0;
  private score = 0;
  private pottedCount = 0;
  private steps = 0;
  private done = false;
  private moving = false;
  private maxSteps: number | null = null;

  reset(seed = 1, maxSteps: number | null = null): GameStepResult {
    this.maxSteps = maxSteps;
    this.rng = createRng(seed);
    this.balls = [
      { x: 0.25, y: 0.5, vx: 0, vy: 0, color: '#f8fafc', potted: false, isCue: true },
      { x: 0.62, y: 0.5 + (this.rng() - 0.5) * 0.16, vx: 0, vy: 0, color: '#facc15', potted: false },
      { x: 0.72, y: 0.35 + (this.rng() - 0.5) * 0.1, vx: 0, vy: 0, color: '#fb7185', potted: false },
      { x: 0.72, y: 0.65 + (this.rng() - 0.5) * 0.1, vx: 0, vy: 0, color: '#38bdf8', potted: false },
      { x: 0.80, y: 0.5 + (this.rng() - 0.5) * 0.12, vx: 0, vy: 0, color: '#c084fc', potted: false },
    ];
    this.aimAngle = (this.rng() - 0.5) * 0.8;
    this.shotsLeft = 12;
    this.stepsSinceShot = 0;
    this.score = 0;
    this.pottedCount = 0;
    this.steps = 0;
    this.done = false;
    this.moving = false;
    return { observation: this.getObservation(), done: false, score: 0, events: {} };
  }

  private getNearestTarget(): PoolBall | null {
    const cue = this.balls[0];
    let best: PoolBall | null = null;
    let bestD = Infinity;
    for (let i = 1; i < this.balls.length; i++) {
      const b = this.balls[i];
      if (b.potted) continue;
      const d = Math.hypot(b.x - cue.x, b.y - cue.y);
      if (d < bestD) {
        bestD = d;
        best = b;
      }
    }
    return best;
  }

  private stepPhysics(): { pottedBall: boolean; scratch: boolean; hitTarget: boolean } {
    const r = 0.026;
    let pottedBall = false;
    let scratch = false;
    let hitTarget = false;

    for (let sub = 0; sub < 3; sub++) {
      for (const b of this.balls) {
        if (b.potted) continue;
        b.x += b.vx / 3;
        b.y += b.vy / 3;
        b.vx *= 0.991;
        b.vy *= 0.991;

        // Cushion bounces
        if (b.x < 0.06 + r) {
          b.x = 0.06 + r;
          b.vx = Math.abs(b.vx) * 0.88;
        } else if (b.x > 0.94 - r) {
          b.x = 0.94 - r;
          b.vx = -Math.abs(b.vx) * 0.88;
        }
        if (b.y < 0.09 + r) {
          b.y = 0.09 + r;
          b.vy = Math.abs(b.vy) * 0.88;
        } else if (b.y > 0.91 - r) {
          b.y = 0.91 - r;
          b.vy = -Math.abs(b.vy) * 0.88;
        }
      }

      // Elastic ball-ball collisions
      for (let i = 0; i < this.balls.length; i++) {
        const a = this.balls[i];
        if (a.potted) continue;
        for (let j = i + 1; j < this.balls.length; j++) {
          const b = this.balls[j];
          if (b.potted) continue;
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const dist = Math.hypot(dx, dy);
          const minD = r * 2;
          if (dist < minD && dist > 0.0001) {
            const nx = dx / dist;
            const ny = dy / dist;
            const overlap = (minD - dist) * 0.5;
            a.x -= nx * overlap;
            a.y -= ny * overlap;
            b.x += nx * overlap;
            b.y += ny * overlap;

            const rvx = b.vx - a.vx;
            const rvy = b.vy - a.vy;
            const velAlongNormal = rvx * nx + rvy * ny;
            if (velAlongNormal < 0) {
              const imp = -0.96 * velAlongNormal;
              a.vx -= imp * nx;
              a.vy -= imp * ny;
              b.vx += imp * nx;
              b.vy += imp * ny;
              if (a.isCue || b.isCue) hitTarget = true;
            }
          }
        }
      }

      // Pocket checks
      for (const b of this.balls) {
        if (b.potted) continue;
        for (const p of POCKETS) {
          if (Math.hypot(b.x - p.x, b.y - p.y) < 0.055) {
            if (b.isCue) {
              scratch = true;
              b.x = 0.25;
              b.y = 0.5;
              b.vx = 0;
              b.vy = 0;
            } else {
              b.potted = true;
              b.vx = 0;
              b.vy = 0;
              pottedBall = true;
              this.pottedCount++;
              this.score += 100;
            }
            break;
          }
        }
      }
    }

    // Stop threshold
    let anyMoving = false;
    for (const b of this.balls) {
      if (b.potted) continue;
      if (Math.hypot(b.vx, b.vy) < 0.0012) {
        b.vx = 0;
        b.vy = 0;
      } else {
        anyMoving = true;
      }
    }
    this.moving = anyMoving;
    return { pottedBall, scratch, hitTarget };
  }

  step(action: number): GameStepResult {
    if (this.done) {
      return { observation: this.getObservation(), done: true, score: this.score, events: {} };
    }

    this.steps++;
    const events: Record<string, number | boolean> = {
      shotFired: false,
      hitTarget: false,
      pottedBall: false,
      scratch: false,
      clearedTable: false,
    };

    if (!this.moving) {
      // action === -1 is Manual-Play Idle (don't rotate or burn shots/timeout while aiming!)
      if (action >= 0) {
        this.stepsSinceShot++;
      }
      if (action === 0) {
        this.aimAngle -= 0.175;
      } else if (action === 1) {
        this.aimAngle += 0.175;
      } else if (action === 2 || action === 3) {
        const power = action === 2 ? 0.036 : 0.058;
        const cue = this.balls[0];
        cue.vx = Math.cos(this.aimAngle) * power;
        cue.vy = Math.sin(this.aimAngle) * power;
        this.shotsLeft--;
        this.stepsSinceShot = 0;
        this.moving = true;
        events.shotFired = true;
      } else if (action >= 4 && action <= 6) {
        // 1-Step direct shot toward nearest target ball with cut-angle offset (-0.18 / 0 / +0.18 rad)
        const cue = this.balls[0];
        const target = this.getNearestTarget();
        const baseAng = target ? Math.atan2(target.y - cue.y, target.x - cue.x) : this.aimAngle;
        const cutOffset = action === 4 ? -0.18 : action === 6 ? 0.18 : 0;
        this.aimAngle = baseAng + cutOffset;
        const power = 0.052;
        cue.vx = Math.cos(this.aimAngle) * power;
        cue.vy = Math.sin(this.aimAngle) * power;
        this.shotsLeft--;
        this.stepsSinceShot = 0;
        this.moving = true;
        events.shotFired = true;
      }
    }

    if (this.moving) {
      // Simulate 8 ticks per AI step so shots resolve briskly & cleanly
      for (let k = 0; k < 8 && this.moving; k++) {
        const phys = this.stepPhysics();
        if (phys.hitTarget) {
          events.hitTarget = true;
          this.score += 10;
        }
        if (phys.pottedBall) events.pottedBall = true;
        if (phys.scratch) events.scratch = true;
      }
    }

    const remaining = this.balls.slice(1).filter((b) => !b.potted).length;
    if (remaining === 0) {
      this.score += 250;
      this.done = true;
      events.clearedTable = true;
    } else if (!this.moving && (this.shotsLeft <= 0 || this.stepsSinceShot > 80)) {
      this.done = true;
    } else if (this.maxSteps && this.steps >= this.maxSteps) {
      this.done = true;
    }

    return { observation: this.getObservation(), done: this.done, score: this.score, events };
  }

  getObservation(): number[] {
    const cue = this.balls[0];
    const target = this.getNearestTarget();
    if (!target) {
      return [0, cue.x, cue.y, 0, 0, 0, 0, 0, 0];
    }
    const desiredAngle = Math.atan2(target.y - cue.y, target.x - cue.x);
    let angleDiff = desiredAngle - this.aimAngle;
    while (angleDiff > Math.PI) angleDiff -= Math.PI * 2;
    while (angleDiff < -Math.PI) angleDiff += Math.PI * 2;

    // Nearest pocket to target ball
    let bestP = POCKETS[0];
    let bestPD = Infinity;
    for (const p of POCKETS) {
      const d = Math.hypot(p.x - target.x, p.y - target.y);
      if (d < bestPD) {
        bestPD = d;
        bestP = p;
      }
    }

    const remaining = this.balls.slice(1).filter((b) => !b.potted).length;
    return [
      angleDiff / Math.PI,
      cue.x * 2 - 1,
      cue.y * 2 - 1,
      target.x - cue.x,
      target.y - cue.y,
      Math.hypot(target.x - cue.x, target.y - cue.y),
      bestP.x - target.x,
      bestP.y - target.y,
      remaining / 4,
    ];
  }

  getStateSummary(): Record<string, number | boolean> {
    const obs = this.getObservation();
    return {
      score: this.score,
      pottedCount: this.pottedCount,
      shotsLeft: this.shotsLeft,
      aimError: Math.abs(obs[0]),
      done: this.done,
    };
  }

  getScore(): number {
    return this.score;
  }

  isDone(): boolean {
    return this.done;
  }

  mapKeyToAction(pressed: Set<string>, lastKey: string | null): number | null {
    if (pressed.has('ArrowLeft') || pressed.has('a')) return 0;
    if (pressed.has('ArrowRight') || pressed.has('d')) return 1;
    if (lastKey === ' ' || lastKey === 'Enter') return 3;
    if (lastKey === 'ArrowUp' || lastKey === 'w') return 2;
    return -1; // Idle: keep aim steady when no key is pressed!
  }

  render(ctx: CanvasRenderingContext2D, w: number, h: number, compact = false): void {
    // Table rail
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, w, h);

    // Emerald cyber-felt
    const padX = w * 0.05;
    const padY = h * 0.08;
    ctx.fillStyle = '#064e3b';
    ctx.fillRect(padX, padY, w - padX * 2, h - padY * 2);
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = compact ? 1.5 : 2.5;
    ctx.strokeRect(padX, padY, w - padX * 2, h - padY * 2);

    // Pockets
    ctx.fillStyle = '#020617';
    for (const p of POCKETS) {
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, Math.max(4, Math.min(w, h) * 0.055), 0, Math.PI * 2);
      ctx.fill();
    }

    // Aim laser line when stationary
    const cue = this.balls[0];
    if (!this.moving && !this.done) {
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.75)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = compact ? 1 : 1.8;
      ctx.beginPath();
      ctx.moveTo(cue.x * w, cue.y * h);
      ctx.lineTo(
        (cue.x + Math.cos(this.aimAngle) * 0.35) * w,
        (cue.y + Math.sin(this.aimAngle) * 0.35) * h
      );
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Balls
    const br = Math.max(3.5, Math.min(w, h) * 0.036);
    for (const b of this.balls) {
      if (b.potted) continue;
      ctx.fillStyle = b.color;
      ctx.shadowColor = b.color;
      ctx.shadowBlur = compact ? 2 : 8;
      ctx.beginPath();
      ctx.arc(b.x * w, b.y * h, br, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.shadowBlur = 0;

    if (this.done) {
      ctx.fillStyle =
        this.pottedCount >= 4 ? 'rgba(16, 185, 129, 0.2)' : 'rgba(244, 63, 94, 0.18)';
      ctx.fillRect(0, 0, w, h);
    }
  }
}
