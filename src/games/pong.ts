import { GameEnvironment, GameStepResult } from '../ai/types';
import { createRng } from './rng';

export const PONG_INPUT_LABELS = [
  'Ball X',
  'Ball Y',
  'Ball VX',
  'Ball VY',
  'Eigenes Paddle Y',
  'Delta Y (Ball-Paddle)',
  'Gegner Paddle Y',
  'Ziel-Aufprall Delta Y',
];

export const PONG_ACTION_LABELS = ['Hoch', 'Halten', 'Runter'];

export class PongEnv implements GameEnvironment {
  readonly id = 'pong' as const;
  readonly name = 'Pong';
  readonly inputLabels = PONG_INPUT_LABELS;
  readonly actionLabels = PONG_ACTION_LABELS;
  readonly width = 360;
  readonly height = 240;

  private rng = createRng(1);
  private paddleY = 0.5;
  private oppY = 0.5;
  private ballX = 0.5;
  private ballY = 0.5;
  private ballVx = -0.022;
  private ballVy = 0.015;
  private score = 0;
  private rallies = 0;
  private done = false;
  private steps = 0;
  private maxSteps: number | null = null;
  private oppNet: { forwardRaw(obs: number[]): Float32Array } | null = null;
  private oppObsBuf: number[] = new Array(8).fill(0);

  private readonly paddleH = 0.17;
  private readonly paddleSpeed = 0.032;

  setOpponentNet(net: { forwardRaw(obs: number[]): Float32Array } | null): void {
    this.oppNet = net;
  }

  reset(seed = 1, maxSteps: number | null = null): GameStepResult {
    this.maxSteps = maxSteps;
    this.rng = createRng(seed);
    this.paddleY = 0.5;
    this.oppY = 0.5;
    this.score = 0;
    this.rallies = 0;
    this.done = false;
    this.steps = 0;
    this.serveBall();
    return { observation: this.getObservation(), done: false, score: 0, events: {} };
  }

  private serveBall(): void {
    this.ballX = 0.55;
    this.ballY = 0.2 + this.rng() * 0.6;
    const angle = (this.rng() - 0.5) * 0.9;
    // Escalating serve speed so scoring against the opponent doesn't reset back to slow-mo!
    const speed = Math.min(0.068, 0.026 + this.score * 0.00025);
    this.ballVx = -Math.cos(angle) * speed;
    this.ballVy = Math.sin(angle) * speed;
  }

  private predictRightImpactY(): number {
    if (this.ballVx <= 1e-5) return 0.5;
    const dist = Math.max(0, 0.925 - this.ballX);
    const t = dist / this.ballVx;
    const rawY = this.ballY + this.ballVy * t;
    const lo = 0.02;
    const hi = 0.98;
    const span = hi - lo;
    const period = span * 2;
    const shifted = (((rawY - lo) % period) + period) % period;
    return shifted <= span ? lo + shifted : hi - (shifted - span);
  }

  step(action: number): GameStepResult {
    if (this.done) {
      return { observation: this.getObservation(), done: true, score: this.score, events: {} };
    }

    this.steps++;
    if (action === 0) this.paddleY -= this.paddleSpeed;
    else if (action === 2) this.paddleY += this.paddleSpeed;
    this.paddleY = Math.max(this.paddleH / 2, Math.min(1 - this.paddleH / 2, this.paddleY));

    // Right paddle: either Self-Play AI clone (mirrored 8 sensors!) or adaptive Bot
    if (this.oppNet) {
      const m = this.oppObsBuf;
      const rightImpactY = this.predictRightImpactY();
      m[0] = (1 - this.ballX) * 2 - 1;
      m[1] = this.ballY * 2 - 1;
      m[2] = -this.ballVx * 8;
      m[3] = this.ballVy * 8;
      m[4] = this.oppY * 2 - 1;
      m[5] = (this.ballY - this.oppY) * 2;
      m[6] = this.paddleY * 2 - 1;
      m[7] = (rightImpactY - this.oppY) * 2;
      const out = this.oppNet.forwardRaw(m);
      let oppAct = 0;
      if (out[1] > out[oppAct]) oppAct = 1;
      if (out[2] > out[oppAct]) oppAct = 2;
      if (oppAct === 0) this.oppY -= this.paddleSpeed;
      else if (oppAct === 2) this.oppY += this.paddleSpeed;
    } else {
      const oppSpeed = Math.min(0.035, 0.022 + this.score * 0.0005);
      if (this.ballY < this.oppY - 0.025) this.oppY -= oppSpeed;
      else if (this.ballY > this.oppY + 0.025) this.oppY += oppSpeed;
    }
    this.oppY = Math.max(this.paddleH / 2, Math.min(1 - this.paddleH / 2, this.oppY));

    this.ballX += this.ballVx;
    this.ballY += this.ballVy;

    if (this.ballY <= 0.02) {
      this.ballY = 0.02;
      this.ballVy = Math.abs(this.ballVy);
    } else if (this.ballY >= 0.98) {
      this.ballY = 0.98;
      this.ballVy = -Math.abs(this.ballVy);
    }

    const events: Record<string, number | boolean> = {
      hitPaddle: false,
      scored: false,
      missed: false,
    };

    // Left (AI) paddle collision
    if (this.ballX <= 0.075 && this.ballVx < 0) {
      const diff = this.ballY - this.paddleY;
      if (Math.abs(diff) <= this.paddleH / 2 + 0.02) {
        this.ballX = 0.075;
        const speed = Math.min(0.14, Math.hypot(this.ballVx, this.ballVy) * 1.045);
        let bounceAngle = (diff / (this.paddleH / 2)) * 1.02;
        if (Math.abs(bounceAngle) < 0.08) bounceAngle += (this.rng() - 0.5) * 0.16;
        this.ballVx = Math.cos(bounceAngle) * speed;
        this.ballVy = Math.sin(bounceAngle) * speed;
        this.rallies++;
        this.score++;
        events.hitPaddle = true;
      } else if (this.ballX <= 0.02) {
        this.done = true;
        events.missed = true;
      }
    }

    // Right (opponent) paddle collision
    if (this.ballX >= 0.925 && this.ballVx > 0) {
      const diff = this.ballY - this.oppY;
      if (Math.abs(diff) <= this.paddleH / 2 + 0.02) {
        this.ballX = 0.925;
        const speed = Math.min(0.14, Math.hypot(this.ballVx, this.ballVy) * 1.02);
        const bounceAngle = (diff / (this.paddleH / 2)) * 0.92;
        this.ballVx = -Math.cos(bounceAngle) * speed;
        this.ballVy = Math.sin(bounceAngle) * speed;
      } else if (this.ballX >= 0.98) {
        this.score += 3;
        events.scored = true;
        this.serveBall();
      }
    }

    if (this.maxSteps && this.steps >= this.maxSteps) {
      this.done = true;
    }

    return {
      observation: this.getObservation(),
      done: this.done,
      score: this.score,
      events,
    };
  }

  /** Analytical bounce-reflection prediction: where the incoming ball will hit x = 0.075 */
  private predictImpactY(): number {
    if (this.ballVx >= -1e-5) return 0.5; // Ball flying away -> neutral center wait position
    const dist = Math.max(0, this.ballX - 0.075);
    const t = dist / -this.ballVx;
    let rawY = this.ballY + this.ballVy * t;
    // Reflect cleanly between top (0.02) and bottom (0.98) walls
    const lo = 0.02;
    const hi = 0.98;
    const span = hi - lo;
    let shifted = rawY - lo;
    const period = span * 2;
    shifted = ((shifted % period) + period) % period;
    return shifted <= span ? lo + shifted : hi - (shifted - span);
  }

  getObservation(): number[] {
    const impactY = this.predictImpactY();
    return [
      this.ballX * 2 - 1,
      this.ballY * 2 - 1,
      this.ballVx * 8,
      this.ballVy * 8,
      this.paddleY * 2 - 1,
      (this.ballY - this.paddleY) * 2,
      this.oppY * 2 - 1,
      (impactY - this.paddleY) * 2,
    ];
  }

  getStateSummary(): Record<string, number | boolean> {
    return {
      score: this.score,
      rallies: this.rallies,
      deltaY: Math.abs(this.ballY - this.paddleY),
      ballComing: this.ballVx < 0,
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
    if (pressed.has('ArrowUp') || pressed.has('w')) return 0;
    if (pressed.has('ArrowDown') || pressed.has('s')) return 2;
    return 1;
  }

  render(ctx: CanvasRenderingContext2D, w: number, h: number, compact = false): void {
    ctx.fillStyle = '#070c18';
    ctx.fillRect(0, 0, w, h);

    // Center dashed line
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.setLineDash([4, 6]);
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.stroke();
    ctx.setLineDash([]);

    const pw = Math.max(4, w * 0.025);
    const ph = h * this.paddleH;

    // AI paddle (cyan)
    ctx.fillStyle = '#22d3ee';
    ctx.shadowColor = '#06b6d4';
    ctx.shadowBlur = compact ? 3 : 10;
    ctx.fillRect(w * 0.05, this.paddleY * h - ph / 2, pw, ph);

    // Opponent paddle (magenta glow in Self-Play, slate-violet for Bot)
    ctx.fillStyle = this.oppNet ? '#e879f9' : '#94a3b8';
    ctx.shadowColor = this.oppNet ? '#d946ef' : '#64748b';
    ctx.fillRect(w * 0.95 - pw, this.oppY * h - ph / 2, pw, ph);

    if (this.oppNet && !compact) {
      ctx.shadowBlur = 0;
      ctx.fillStyle = 'rgba(232, 121, 249, 0.85)';
      ctx.font = 'bold 10px JetBrains Mono, monospace';
      ctx.textAlign = 'right';
      ctx.fillText('SELF-PLAY AI', w - 10, 16);
      ctx.textAlign = 'start';
    }

    // Ball
    ctx.fillStyle = '#f8fafc';
    ctx.shadowColor = '#38bdf8';
    ctx.beginPath();
    ctx.arc(this.ballX * w, this.ballY * h, Math.max(3, w * 0.018), 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    if (this.done) {
      ctx.fillStyle = 'rgba(244, 63, 94, 0.18)';
      ctx.fillRect(0, 0, w, h);
    }
  }
}
