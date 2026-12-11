// Persona audio playback with an adaptive jitter buffer. This is the master clock:
// it reports which session time (t_ms) is playing so avatar frames can follow it.
/* global sampleRate, currentTime, currentFrame, AudioWorkletProcessor, registerProcessor */

const MS = sampleRate / 1000;

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = []; // { t: ms of first sample, s: Float32Array, off: samples consumed }
    this.queued = 0; // samples
    this.playing = false;
    // The server sends 200 ms chunks, so the buffer level saw-tooths by one chunk.
    // "target" is jitter headroom ON TOP of that: playback starts at chunk + target, which
    // keeps the low-water mark near target. Average added latency ≈ target + chunk / 2.
    this.minTarget = 40 * MS;
    this.maxTarget = 300 * MS;
    this.target = 80 * MS;
    this.chunkLen = 200 * MS;
    this.underruns = 0;
    this.droppedMs = 0;
    this.lastUnderrunFrame = 0;
    this.lastDecreaseFrame = 0;
    this.lastReportFrame = 0;
    this.headT = -1;
    this.graceUntil = 0; // after a flush, an empty queue is expected — not network jitter
    this.port.onmessage = (e) => this.onMessage(e.data);
  }

  onMessage(msg) {
    if (msg.type === "chunk") {
      this.queue.push({ t: msg.t, s: msg.samples, off: 0 });
      this.chunkLen = msg.samples.length;
      this.queued += msg.samples.length;
    } else if (msg.type === "flush") {
      // Drop queued chunks after max(after, playhead) — never the one that is playing.
      const keepUntil = Math.max(msg.afterT, this.headT);
      const kept = [];
      let queued = 0;
      for (let i = 0; i < this.queue.length; i++) {
        const c = this.queue[i];
        if (i === 0 && c.off > 0) { kept.push(c); queued += c.s.length - c.off; continue; }
        if (c.t <= keepUntil) { kept.push(c); queued += c.s.length - c.off; }
      }
      this.queue = kept;
      this.queued = queued;
      this.graceUntil = currentFrame + 0.6 * sampleRate;
    } else if (msg.type === "reset") {
      this.queue = [];
      this.queued = 0;
      this.playing = false;
      this.headT = -1;
    }
  }

  dropSamples(n) {
    while (n > 0 && this.queue.length) {
      const c = this.queue[0];
      const take = Math.min(n, c.s.length - c.off);
      c.off += take;
      n -= take;
      this.queued -= take;
      this.droppedMs += take / MS;
      if (c.off >= c.s.length) this.queue.shift();
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    const n = out.length;
    let startT = this.headT;

    if (!this.playing) {
      if (this.queued >= this.chunkLen + this.target) {
        this.playing = true;
      } else {
        out.fill(0);
        this.report(startT, n);
        return true;
      }
    }

    // A burst after a network stall: skip ahead so latency stays bounded.
    if (this.queued > this.chunkLen + this.target + 250 * MS) this.dropSamples(this.queued - this.chunkLen - this.target);

    let i = 0;
    startT = this.queue.length ? this.queue[0].t + this.queue[0].off / MS : this.headT;
    while (i < n) {
      if (!this.queue.length) {
        out.fill(0, i);
        this.playing = false;
        if (currentFrame > this.graceUntil) {
          this.underruns++;
          this.lastUnderrunFrame = currentFrame;
          this.target = Math.min(this.maxTarget, this.target + 40 * MS);
        }
        break;
      }
      const c = this.queue[0];
      const take = Math.min(n - i, c.s.length - c.off);
      out.set(c.s.subarray(c.off, c.off + take), i);
      c.off += take;
      i += take;
      this.queued -= take;
      this.headT = c.t + c.off / MS;
      if (c.off >= c.s.length) this.queue.shift();
    }
    // Stable for 20 s → creep the buffer back down for lower latency.
    if (
      currentFrame - this.lastUnderrunFrame > 20 * sampleRate &&
      currentFrame - this.lastDecreaseFrame > 5 * sampleRate &&
      this.target > this.minTarget
    ) {
      this.target = Math.max(this.minTarget, this.target - 10 * MS);
      this.lastDecreaseFrame = currentFrame;
    }
    this.report(startT, n);
    return true;
  }

  report(startT, n) {
    if (currentFrame - this.lastReportFrame < 0.03 * sampleRate) return;
    this.lastReportFrame = currentFrame;
    this.port.postMessage({
      type: "state",
      startT, // t_ms of the first sample of this render quantum
      endT: this.headT,
      ctxTime: currentTime, // context time at which this quantum starts playing
      playing: this.playing,
      bufferedMs: this.queued / MS,
      targetMs: this.target / MS,
      underruns: this.underruns,
      droppedMs: this.droppedMs,
      quantum: n,
    });
  }
}

registerProcessor("playback-processor", PlaybackProcessor);
