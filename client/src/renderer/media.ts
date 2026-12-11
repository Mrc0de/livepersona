// Local media: mic capture (16 kHz frames), webcam capture (JPEG at N fps), persona playback.

export class MicCapture {
  private ctx?: AudioContext;
  private stream?: MediaStream;
  private node?: AudioWorkletNode;
  level = 0;
  muted = false;

  async start(deviceId: string, onFrame: (pcm: Int16Array) => void): Promise<string> {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: deviceId ? { exact: deviceId } : undefined,
        channelCount: 1,
        // Headphones are assumed, but echo cancellation is cheap insurance.
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    this.ctx = new AudioContext({ latencyHint: "interactive" });
    await this.ctx.audioWorklet.addModule(new URL("./worklets/capture-processor.js", import.meta.url));
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "capture-processor", { numberOfInputs: 1, numberOfOutputs: 0 });
    this.node.port.onmessage = (e: MessageEvent) => {
      if (e.data.type !== "frame") return;
      this.level = this.level * 0.7 + e.data.level * 0.3;
      if (!this.muted) onFrame(e.data.pcm as Int16Array);
    };
    source.connect(this.node);
    await this.ctx.resume();
    return this.stream.getAudioTracks()[0]?.label ?? "microphone";
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    this.stream?.getAudioTracks().forEach((t) => (t.enabled = !muted));
    if (muted) this.level = 0;
  }

  stop(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.node?.disconnect();
    void this.ctx?.close();
    this.stream = undefined;
    this.ctx = undefined;
    this.level = 0;
  }
}

export class CameraCapture {
  private stream?: MediaStream;
  private timer?: number;
  private busy = false;
  private canvas?: OffscreenCanvas;

  async start(deviceId: string, fps: number, preview: HTMLVideoElement, onJpeg: (jpeg: Uint8Array) => void): Promise<void> {
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { deviceId: deviceId ? { exact: deviceId } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    preview.srcObject = this.stream;
    await preview.play().catch(() => undefined);
    this.setFps(fps, preview, onJpeg);
  }

  setFps(fps: number, preview: HTMLVideoElement, onJpeg: (jpeg: Uint8Array) => void): void {
    if (this.timer !== undefined) clearInterval(this.timer);
    this.timer = window.setInterval(() => void this.grab(preview, onJpeg), 1000 / fps);
  }

  private async grab(video: HTMLVideoElement, onJpeg: (jpeg: Uint8Array) => void): Promise<void> {
    if (this.busy || video.videoWidth === 0) return;
    this.busy = true;
    try {
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      const w = Math.round(video.videoWidth * scale);
      const h = Math.round(video.videoHeight * scale);
      if (!this.canvas || this.canvas.width !== w || this.canvas.height !== h) this.canvas = new OffscreenCanvas(w, h);
      const g = this.canvas.getContext("2d")!;
      g.drawImage(video, 0, 0, w, h);
      const blob = await this.canvas.convertToBlob({ type: "image/jpeg", quality: 0.8 });
      onJpeg(new Uint8Array(await blob.arrayBuffer()));
    } finally {
      this.busy = false;
    }
  }

  stop(preview?: HTMLVideoElement): void {
    if (this.timer !== undefined) clearInterval(this.timer);
    this.timer = undefined;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = undefined;
    if (preview) preview.srcObject = null;
  }

  get active(): boolean {
    return !!this.stream;
  }
}

export interface PlayerState {
  startT: number;
  endT: number;
  ctxTime: number;
  playing: boolean;
  bufferedMs: number;
  targetMs: number;
  underruns: number;
  droppedMs: number;
  quantum: number;
}

/** 24 kHz playback through the jitter-buffer worklet; exposes the audible session time. */
export class Player {
  private ctx?: AudioContext;
  private node?: AudioWorkletNode;
  state?: PlayerState;

  async start(sinkId: string): Promise<void> {
    this.ctx = new AudioContext({ sampleRate: 24000, latencyHint: "interactive" });
    await this.ctx.audioWorklet.addModule(new URL("./worklets/playback-processor.js", import.meta.url));
    this.node = new AudioWorkletNode(this.ctx, "playback-processor", { numberOfInputs: 0, outputChannelCount: [1] });
    this.node.port.onmessage = (e: MessageEvent) => {
      if (e.data.type === "state") this.state = e.data as PlayerState;
    };
    this.node.connect(this.ctx.destination);
    await this.setSink(sinkId);
    await this.ctx.resume();
  }

  async setSink(sinkId: string): Promise<void> {
    const ctx = this.ctx as (AudioContext & { setSinkId?: (id: string) => Promise<void> }) | undefined;
    if (ctx?.setSinkId && sinkId) {
      try {
        await ctx.setSinkId(sinkId);
      } catch (err) {
        console.warn("setSinkId failed", err);
      }
    }
  }

  push(tMs: number, pcm: Int16Array): void {
    if (!this.node) return;
    const f = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
    this.node.port.postMessage({ type: "chunk", t: tMs, samples: f }, [f.buffer]);
  }

  flush(afterT: number): void {
    this.node?.port.postMessage({ type: "flush", afterT });
  }

  /** Session time (ms) of the sample reaching the listener's ears right now, or null while buffering. */
  audibleMs(): number | null {
    const s = this.state;
    const ctx = this.ctx;
    if (!s || !ctx || s.startT < 0) return null;
    const out = (ctx.outputLatency || 0) + (ctx.baseLatency || 0);
    if (!s.playing) return Math.max(0, s.endT - out * 1000);
    const now = s.startT + (ctx.currentTime - s.ctxTime) * 1000;
    return Math.min(now, s.endT) - out * 1000;
  }

  stop(): void {
    this.node?.disconnect();
    void this.ctx?.close();
    this.ctx = undefined;
    this.node = undefined;
    this.state = undefined;
  }
}
