// Mic capture: resamples the device rate to 16 kHz (windowed-sinc, anti-aliased)
// and posts 20 ms frames (320 samples) of int16 PCM plus a level for the meter.
/* global sampleRate, AudioWorkletProcessor, registerProcessor */

const OUT_RATE = 16000;
const FRAME = 320;
const HALF_TAPS = 24;

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / OUT_RATE; // input samples per output sample
    this.fc = Math.min(1, OUT_RATE / sampleRate) * 0.9; // normalised cutoff
    this.hist = new Float32Array(16384);
    this.histLen = 0;
    this.pos = HALF_TAPS; // fractional read position in hist (needs HALF_TAPS of history)
    this.frame = new Int16Array(FRAME);
    this.frameLen = 0;
    this.sumSq = 0;
    this.enabled = true;
    this.port.onmessage = (e) => {
      if (e.data && e.data.type === "enabled") this.enabled = !!e.data.value;
    };
  }

  kernel(d) {
    if (d === 0) return this.fc;
    const x = Math.PI * this.fc * d;
    const w = 0.42 + 0.5 * Math.cos((Math.PI * d) / HALF_TAPS) + 0.08 * Math.cos((2 * Math.PI * d) / HALF_TAPS); // Blackman
    return (this.fc * Math.sin(x)) / x * w;
  }

  emit(sample) {
    const s = Math.max(-1, Math.min(1, sample));
    this.frame[this.frameLen++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    this.sumSq += s * s;
    if (this.frameLen === FRAME) {
      const out = this.frame;
      const level = Math.sqrt(this.sumSq / FRAME);
      this.port.postMessage({ type: "frame", pcm: out, level }, [out.buffer]);
      this.frame = new Int16Array(FRAME);
      this.frameLen = 0;
      this.sumSq = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !this.enabled) return true;
    const ch0 = input[0];
    const n = ch0.length;
    // Mix down to mono into the history buffer.
    if (this.histLen + n > this.hist.length) {
      const bigger = new Float32Array(this.hist.length * 2);
      bigger.set(this.hist.subarray(0, this.histLen));
      this.hist = bigger;
    }
    for (let i = 0; i < n; i++) {
      let v = 0;
      for (let c = 0; c < input.length; c++) v += input[c][i];
      this.hist[this.histLen + i] = v / input.length;
    }
    this.histLen += n;

    if (this.ratio === 1) {
      for (let i = HALF_TAPS; i < this.histLen; i++) this.emit(this.hist[i]);
      this.hist.copyWithin(0, this.histLen - HALF_TAPS, this.histLen);
      this.histLen = HALF_TAPS;
      return true;
    }

    while (this.pos + HALF_TAPS < this.histLen) {
      const base = Math.floor(this.pos);
      const frac = this.pos - base;
      let acc = 0;
      for (let k = -HALF_TAPS + 1; k <= HALF_TAPS; k++) {
        acc += this.hist[base + k] * this.kernel(k - frac);
      }
      this.emit(acc);
      this.pos += this.ratio;
    }
    // Drop consumed history, keeping HALF_TAPS samples before the read position.
    const drop = Math.floor(this.pos) - HALF_TAPS;
    if (drop > 0) {
      this.hist.copyWithin(0, drop, this.histLen);
      this.histLen -= drop;
      this.pos -= drop;
    }
    return true;
  }
}

registerProcessor("capture-processor", CaptureProcessor);
