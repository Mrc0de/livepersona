// Avatar frames: decoded off the main thread (createImageBitmap) and shown when the
// audio clock reaches their timestamp. Frames more than 80 ms late are dropped.

interface Frame {
  t: number;
  bmp: ImageBitmap;
}

const LATE_MS = 80;

export class AvatarView {
  private frames: Frame[] = [];
  private current?: Frame;
  private g: CanvasRenderingContext2D;
  private aspect = 16 / 9;
  private drawnTimes: number[] = [];
  dropped = 0;
  decoded = 0;

  constructor(private canvas: HTMLCanvasElement) {
    this.g = canvas.getContext("2d", { alpha: false })!;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  setVideoSize(w: number, h: number): void {
    this.aspect = w / h;
    this.resize();
  }

  add(tMs: number, jpegs: Uint8Array[]): void {
    jpegs.forEach((jpeg, i) => {
      const t = tMs + i * 40;
      createImageBitmap(new Blob([jpeg as BlobPart], { type: "image/jpeg" }))
        .then((bmp) => {
          this.decoded++;
          // Keep sorted by t; decodes can resolve out of order.
          let k = this.frames.length;
          while (k > 0 && this.frames[k - 1].t > t) k--;
          this.frames.splice(k, 0, { t, bmp });
          while (this.frames.length > 150) this.frames.shift()!.bmp.close();
        })
        .catch(() => undefined);
    });
  }

  flush(afterT: number): void {
    this.frames = this.frames.filter((f) => {
      if (f.t > afterT) {
        f.bmp.close();
        return false;
      }
      return true;
    });
  }

  clear(): void {
    this.frames.forEach((f) => f.bmp.close());
    this.frames = [];
    this.current?.bmp.close();
    this.current = undefined;
    this.g.fillStyle = "#0d0f13";
    this.g.fillRect(0, 0, this.canvas.width, this.canvas.height);
  }

  /** Call every animation frame with the audible session time. */
  tick(playheadMs: number | null): void {
    if (playheadMs === null) return;
    let next: Frame | undefined;
    while (this.frames.length && this.frames[0].t <= playheadMs) {
      const f = this.frames.shift()!;
      if (next) {
        // Superseded before it could be shown.
        if (playheadMs - next.t > LATE_MS) this.dropped++;
        next.bmp.close();
      }
      next = f;
    }
    if (!next) return;
    if (playheadMs - next.t > LATE_MS && this.frames.length) {
      this.dropped++;
      next.bmp.close();
      return;
    }
    this.current?.bmp.close();
    this.current = next;
    this.draw();
    const now = performance.now();
    this.drawnTimes.push(now);
    while (this.drawnTimes.length && now - this.drawnTimes[0] > 1000) this.drawnTimes.shift();
  }

  get fps(): number {
    return this.drawnTimes.length;
  }

  private resize(): void {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.draw();
  }

  private draw(): void {
    const { width: cw, height: ch } = this.canvas;
    this.g.fillStyle = "#0d0f13";
    this.g.fillRect(0, 0, cw, ch);
    if (!this.current) return;
    const bmp = this.current.bmp;
    const aspect = bmp.width / bmp.height || this.aspect;
    let w = cw;
    let h = cw / aspect;
    if (h > ch) {
      h = ch;
      w = ch * aspect;
    }
    this.g.imageSmoothingQuality = "high";
    this.g.drawImage(bmp, (cw - w) / 2, (ch - h) / 2, w, h);
  }
}
