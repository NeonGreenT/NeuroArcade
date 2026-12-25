import { GameEnvironment, GameStepResult } from '../ai/types';
import { createRng } from './rng';

export const PINBALL_INPUT_LABELS = [
  'Ball X',
  'Ball Y',
  'Ball VX',
  'Ball VY',
  'Nähe Linker Flipper',
  'Nähe Rechter Flipper',
  'Linker Flipper',
  'Rechter Flipper',
];

export const PINBALL_ACTION_LABELS = ['Nichts', 'Links Flip', 'Rechts Flip', 'Beide Flip'];

interface Bumper {
  x: number;
  y: number;
  r: number;
  pts: number;
  flash: number;
}

// Aspect ratio height/width = 460/240 ≈ 1.92 for classic tall pinball playfield!
const ASPECT = 460 / 240;

export class PinballEnv implements GameEnvironment {
  readonly id = 'pinball' as const;
  readonly name = 'Pinball';
  readonly inputLabels = PINBALL_INPUT_LABELS;
  readonly actionLabels = PINBALL_ACTION_LABELS;
  readonly width = 240;
  readonly height = 460;

  private rng = createRng(1);
  private bx = 0.5;
  private by = 0.2;
  private vx = 0;
  private vy = 0;
  private leftFlip = 0; // 0..1 animation angle
  private rightFlip = 0;
  private leftCooldown = 0;
  private rightCooldown = 0;
  private stuckTicks = 0;
  private bumpers: Bumper[] = [];
  private trail: { x: number; y: number }[] = [];
  private score = 0;
  private bumperHits = 0;
  private flipperHits = 0;
  private steps = 0;
  private done = false;
  private maxSteps: number | null = null;

  reset(seed = 1, maxSteps: number | null = null): GameStepResult {
    this.maxSteps = maxSteps;
    this.rng = createRng(seed);
    this.bx = 0.22 + this.rng() * 0.56;
    this.by = 0.12;
    this.vx = (this.rng() - 0.5) * 0.022;
    this.vy = 0.004;
    this.leftFlip = 0;
    this.rightFlip = 0;
    this.leftCooldown = 0;
    this.rightCooldown = 0;
    this.stuckTicks = 0;
    this.trail = [];
    this.score = 0;
    this.bumperHits = 0;
    this.flipperHits = 0;
    this.steps = 0;
    this.done = false;
    this.bumpers = [
      { x: 0.30, y: 0.16, r: 0.068, pts: 50, flash: 0 },
      { x: 0.70, y: 0.16, r: 0.068, pts: 50, flash: 0 },
      { x: 0.50, y: 0.28, r: 0.078, pts: 100, flash: 0 },
      { x: 0.24, y: 0.39, r: 0.052, pts: 30, flash: 0 },
      { x: 0.76, y: 0.39, r: 0.052, pts: 30, flash: 0 },
    ];
    return { observation: this.getObservation(), done: false, score: 0, events: {} };
  }

  private getFlipperSegment(side: 'left' | 'right', flipVal: number) {
    const pivotY = 0.90;
    const len = 0.31;
    if (side === 'left') {
      const px = 0.13;
      // Down (+0.34 rad) to Up (-0.46 rad)
      const angle = 0.34 - flipVal * 0.80;
      return {
        x1: px,
        y1: pivotY,
        x2: px + Math.cos(angle) * len,
        y2: pivotY + (Math.sin(angle) * len) / ASPECT,
      };
    } else {
      const px = 0.87;
      const angle = Math.PI - 0.34 + flipVal * 0.80;
      return {
        x1: px,
        y1: pivotY,
        x2: px + Math.cos(angle) * len,
        y2: pivotY + (Math.sin(angle) * len) / ASPECT,
      };
    }
  }

  step(action: number): GameStepResult {
    if (this.done) {
      return { observation: this.getObservation(), done: true, score: this.score, events: {} };
    }

    this.steps++;
    if (this.leftCooldown > 0) this.leftCooldown--;
    if (this.rightCooldown > 0) this.rightCooldown--;

    const wantLeft = action === 1 || action === 3 ? 1 : 0;
    const wantRight = action === 2 || action === 3 ? 1 : 0;

    const startLeft = this.leftFlip;
    const startRight = this.rightFlip;
    // Fast snappy rise, slightly softer drop — like real solenoids!
    const targetLeft = startLeft + (wantLeft - startLeft) * (wantLeft > startLeft ? 0.52 : 0.35);
    const targetRight = startRight + (wantRight - startRight) * (wantRight > startRight ? 0.52 : 0.35);
    const leftSwing = targetLeft - startLeft;
    const rightSwing = targetRight - startRight;

    const events: Record<string, number | boolean> = {
      bumperHit: false,
      flipperSave: false,
      drained: false,
    };

    const subSteps = 6;
    const ballR = 0.028;

    // Angled gutter wall segments leading seamlessly into the flipper pivots (0.06, 0.70) -> (0.14, 0.84)
    const collideWallSegment = (x1: number, y1: number, x2: number, y2: number, restitution = 0.78) => {
      const sx = x2 - x1;
      const sy = (y2 - y1) * ASPECT;
      const len2 = sx * sx + sy * sy;
      const px = this.bx - x1;
      const py = (this.by - y1) * ASPECT;
      const t = Math.max(0, Math.min(1, (px * sx + py * sy) / len2));
      const cx = x1 + t * sx;
      const cy = y1 + (t * sy) / ASPECT;
      const dx = this.bx - cx;
      const dy = (this.by - cy) * ASPECT;
      const dist = Math.hypot(dx, dy);
      const hitR = ballR + 0.008;
      if (dist < hitR && dist > 0.0001) {
        const nx = dx / dist;
        const ny = dy / dist;
        this.bx = cx + nx * hitR;
        this.by = cy + (ny * hitR) / ASPECT;
        const vyScaled = this.vy * ASPECT;
        const dot = this.vx * nx + vyScaled * ny;
        if (dot < 0) {
          this.vx -= (1 + restitution) * dot * nx;
          this.vy -= ((1 + restitution) * dot * ny) / ASPECT;
        }
      }
    };

    for (let s = 0; s < subSteps; s++) {
      // Interpolate flippers across substeps so they NEVER tunnel through the ball!
      const frac = (s + 1) / subSteps;
      const curLeft = startLeft + leftSwing * frac;
      const curRight = startRight + rightSwing * frac;

      this.vy += 0.00042; // crisp gravity
      this.vx *= 0.9992;
      this.vy *= 0.9992;
      this.bx += this.vx / subSteps;
      this.by += this.vy / subSteps;

      // Outer straight walls
      if (this.bx < 0.06 + ballR) {
        this.bx = 0.06 + ballR;
        this.vx = Math.abs(this.vx) * 0.84;
      } else if (this.bx > 0.94 - ballR) {
        this.bx = 0.94 - ballR;
        this.vx = -Math.abs(this.vx) * 0.84;
      }
      if (this.by < 0.05 + ballR / ASPECT) {
        this.by = 0.05 + ballR / ASPECT;
        this.vy = Math.abs(this.vy) * 0.82;
      }

      // Angled inlanes funneling smoothly onto the flipper pivots!
      collideWallSegment(0.06, 0.81, 0.13, 0.90, 0.65);
      collideWallSegment(0.94, 0.81, 0.87, 0.90, 0.65);

      // Bumpers (aspect-accurate circles!)
      for (const b of this.bumpers) {
        if (b.flash > 0) b.flash = Math.max(0, b.flash - 0.04);
        const dx = this.bx - b.x;
        const dy = (this.by - b.y) * ASPECT;
        const dist = Math.hypot(dx, dy);
        const minD = b.r + ballR;
        if (dist < minD && dist > 0.0001) {
          const nx = dx / dist;
          const ny = dy / dist;
          this.bx = b.x + nx * minD;
          this.by = b.y + (ny * minD) / ASPECT;
          const impulse = 0.036;
          this.vx = nx * impulse + (this.rng() - 0.5) * 0.004;
          this.vy = (ny * impulse) / ASPECT - 0.004;
          b.flash = 1;
          this.score += b.pts;
          this.bumperHits++;
          events.bumperHit = true;
        }
      }

      // Flipper segment collisions (aspect-accurate + substep-interpolated!)
      const checkFlipper = (side: 'left' | 'right', flipVal: number, swing: number) => {
        const seg = this.getFlipperSegment(side, flipVal);
        const sx = seg.x2 - seg.x1;
        const sy = (seg.y2 - seg.y1) * ASPECT;
        const len2 = sx * sx + sy * sy;
        const px = this.bx - seg.x1;
        const py = (this.by - seg.y1) * ASPECT;
        const t = Math.max(0, Math.min(1, (px * sx + py * sy) / len2));
        const cx = seg.x1 + t * sx;
        const cy = seg.y1 + (t * sy) / ASPECT;
        const dx = this.bx - cx;
        const dy = (this.by - cy) * ASPECT;
        const dist = Math.hypot(dx, dy);
        const hitR = ballR + 0.020;
        if (dist < hitR && dist > 0.0001) {
          const nx = dx / dist;
          const ny = dy / dist;
          this.bx = cx + nx * hitR;
          this.by = cy + (ny * hitR) / ASPECT;
          const vyScaled = this.vy * ASPECT;
          const dot = this.vx * nx + vyScaled * ny;
          if (dot < 0) {
            this.vx -= 1.55 * dot * nx;
            this.vy -= (1.55 * dot * ny) / ASPECT;
          }
          // Prevent wedging in the pivot V-notch: gently roll ball toward the blade tip!
          if (t < 0.22) {
            this.vx += side === 'left' ? 0.0025 : -0.0025;
            if (flipVal > 0.4) this.vy -= 0.002;
          }
          // Active upward flip kick!
          if (swing > 0.025) {
            const kick = 0.044 + t * 0.024;
            this.vy = -Math.abs(kick);
            // Aim varies cleanly with where the ball hits along the flipper blade
            const aim = (t - 0.45) * 0.028;
            this.vx = (side === 'left' ? 0.008 + aim : -0.008 - aim) + this.vx * 0.35;
            const cd = side === 'left' ? this.leftCooldown : this.rightCooldown;
            if (cd === 0) {
              this.score += 20;
              this.flipperHits++;
              events.flipperSave = true;
              if (side === 'left') this.leftCooldown = 8;
              else this.rightCooldown = 8;
            }
          }
        }
      };

      checkFlipper('left', curLeft, leftSwing);
      checkFlipper('right', curRight, rightSwing);
    }

    this.leftFlip = targetLeft;
    this.rightFlip = targetRight;

    // Clamp max velocity + anti-stuck guard so ball never wedges on a flipper/wall
    const spd = Math.hypot(this.vx, this.vy * ASPECT);
    if (spd > 0.078) {
      this.vx = (this.vx / spd) * 0.078;
      this.vy = (this.vy / spd) * 0.078;
    }
    if (spd < 0.0035) {
      this.stuckTicks++;
      if (this.stuckTicks > 18) {
        // Gentle roll toward center & slightly up/free
        this.vx += this.bx < 0.5 ? 0.008 : -0.008;
        this.vy -= 0.006;
        this.stuckTicks = 0;
      }
    } else {
      this.stuckTicks = 0;
    }

    this.trail.push({ x: this.bx, y: this.by });
    if (this.trail.length > 12) this.trail.shift();

    if (this.by > 0.99) {
      this.done = true;
      events.drained = true;
    }
    if (this.maxSteps && this.steps >= this.maxSteps) {
      this.done = true;
    }

    return { observation: this.getObservation(), done: this.done, score: this.score, events };
  }

  getObservation(): number[] {
    // Distance proximity (0..1) to left & right flipper strike zones
    const distLeft = Math.hypot(this.bx - 0.29, (this.by - 0.89) * ASPECT);
    const distRight = Math.hypot(this.bx - 0.71, (this.by - 0.89) * ASPECT);
    const nearLeft = Math.max(0, 1 - distLeft / 0.44);
    const nearRight = Math.max(0, 1 - distRight / 0.44);

    return [
      this.bx * 2 - 1,
      this.by * 2 - 1,
      this.vx * 20,
      this.vy * 20,
      nearLeft,
      nearRight,
      this.leftFlip,
      this.rightFlip,
    ];
  }

  getStateSummary(): Record<string, number | boolean> {
    return {
      score: this.score,
      bumperHits: this.bumperHits,
      flipperHits: this.flipperHits,
      ballY: this.by,
      done: this.done,
    };
  }

  getScore(): number {
    return this.score;
  }

  isDone(): boolean {
    return this.done;
  }

  mapKeyToAction(pressed: Set<string>): number | null {
    const l = pressed.has('ArrowLeft') || pressed.has('a') || pressed.has('z');
    const r = pressed.has('ArrowRight') || pressed.has('d') || pressed.has('/');
    if (l && r) return 3;
    if (l) return 1;
    if (r) return 2;
    return 0;
  }

  render(ctx: CanvasRenderingContext2D, w: number, h: number, compact = false): void {
    ctx.fillStyle = '#070b16';
    ctx.fillRect(0, 0, w, h);

    // Table walls & inlane gutters leading directly into the flipper pivots (0.13/0.87, 0.90)
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = compact ? 1.5 : 2.5;
    ctx.beginPath();
    ctx.moveTo(w * 0.06, h * 0.04);
    ctx.lineTo(w * 0.94, h * 0.04);
    ctx.lineTo(w * 0.94, h * 0.81);
    ctx.lineTo(w * 0.87, h * 0.90);
    ctx.moveTo(w * 0.06, h * 0.04);
    ctx.lineTo(w * 0.06, h * 0.81);
    ctx.lineTo(w * 0.13, h * 0.90);
    ctx.stroke();

    // Bumpers
    for (const b of this.bumpers) {
      ctx.fillStyle = b.flash > 0.2 ? '#f43f5e' : '#7c3aed';
      ctx.shadowColor = b.flash > 0.2 ? '#fb7185' : '#8b5cf6';
      ctx.shadowBlur = compact ? 3 : 12;
      ctx.beginPath();
      ctx.arc(b.x * w, b.y * h, b.r * w, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#e9d5ff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.shadowBlur = 0;

    // Flippers
    const drawFlip = (side: 'left' | 'right', flipVal: number) => {
      const seg = this.getFlipperSegment(side, flipVal);
      ctx.strokeStyle = flipVal > 0.5 ? '#67e8f9' : '#22d3ee';
      ctx.lineCap = 'round';
      ctx.lineWidth = Math.max(4, w * 0.04);
      ctx.beginPath();
      ctx.moveTo(seg.x1 * w, seg.y1 * h);
      ctx.lineTo(seg.x2 * w, seg.y2 * h);
      ctx.stroke();
    };
    drawFlip('left', this.leftFlip);
    drawFlip('right', this.rightFlip);

    // Ball trail
    for (let i = 0; i < this.trail.length; i++) {
      const tp = this.trail[i];
      ctx.fillStyle = `rgba(56, 189, 248, ${(i / this.trail.length) * 0.35})`;
      ctx.beginPath();
      ctx.arc(tp.x * w, tp.y * h, Math.max(2, w * 0.022), 0, Math.PI * 2);
      ctx.fill();
    }

    // Ball
    ctx.fillStyle = '#f8fafc';
    ctx.shadowColor = '#38bdf8';
    ctx.shadowBlur = compact ? 3 : 8;
    ctx.beginPath();
    ctx.arc(this.bx * w, this.by * h, Math.max(3, 0.028 * w), 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    if (this.done) {
      ctx.fillStyle = 'rgba(244, 63, 94, 0.18)';
      ctx.fillRect(0, 0, w, h);
    }
  }
}
