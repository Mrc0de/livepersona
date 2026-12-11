// One call: the WebSocket to the Conductor plus local capture and playback.

import { AvatarView } from "./avatar.js";
import { CameraCapture, MicCapture, Player } from "./media.js";
import { packMedia, parseAv, ServerMessage, T_AV, T_CAMERA, T_MIC } from "./protocol.js";
import { Settings, sessionUrl } from "./settings.js";

export const CLIENT_VERSION = "0.1.0";

export type CallState = "idle" | "connecting" | "live" | "ended";

// Close codes the Conductor uses (server/conductor/app.py).
const CLOSE_REASONS: Record<number, string> = {
  4401: "invalid token (check Settings)",
  4409: "the pod is busy: another session is active",
  4503: "the pod is still starting up; try again in a minute",
};

export interface CallEvents {
  onState(state: CallState, detail: string): void;
  onStatus(state: string, detail: string): void;
  onReady(personaName: string): void;
  onCaption(text: string, final: boolean): void;
  onError(message: string, fatal: boolean): void;
  onRtt(ms: number): void;
}

export class Call {
  private ws?: WebSocket;
  private mic = new MicCapture();
  readonly camera = new CameraCapture();
  readonly player = new Player();
  private pingTimer?: number;
  private pingId = 0;
  private pings = new Map<number, number>();
  private t0 = 0;
  private live = false;
  private closedByUs = false;
  muted = false;
  cameraOn = true;
  micLabel = "";
  rtt = 0;
  bytesIn = 0;

  constructor(
    private settings: Settings,
    private avatar: AvatarView,
    private selfView: HTMLVideoElement,
    private ev: CallEvents,
  ) {}

  get micLevel(): number {
    return this.mic.level;
  }

  async start(): Promise<void> {
    const url = sessionUrl(this.settings.podUrl, this.settings.token);
    this.ev.onState("connecting", "starting audio");
    // Audio first (inside the click gesture), then devices, then the socket.
    await this.player.start(this.settings.speakerId);
    try {
      this.micLabel = await this.mic.start(this.settings.micId, (pcm) => this.sendMic(pcm));
    } catch (err) {
      this.ev.onError(`Microphone unavailable: ${(err as Error).message}. Continuing without it.`, false);
    }
    if (this.cameraOn) await this.startCamera();

    this.ev.onState("connecting", "connecting to pod");
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    ws.onopen = () => {
      this.t0 = performance.now();
      ws.send(JSON.stringify({ type: "hello", client_version: CLIENT_VERSION, camera_fps: this.settings.cameraFps, audio_in_rate: 16000 }));
      if (this.muted) ws.send(JSON.stringify({ type: "mic_muted", muted: true }));
      if (!this.cameraOn) ws.send(JSON.stringify({ type: "camera", enabled: false }));
      this.pingTimer = window.setInterval(() => this.ping(), 2000);
      this.ping();
    };
    ws.onmessage = (e) => this.onMessage(e);
    ws.onerror = () => undefined; // onclose carries the outcome
    ws.onclose = (e) => {
      const wasLive = this.live;
      this.teardown();
      if (this.closedByUs) this.ev.onState("ended", "disconnected");
      else if (CLOSE_REASONS[e.code]) this.ev.onState("ended", CLOSE_REASONS[e.code]);
      else if (!wasLive && e.code === 1006) this.ev.onState("ended", "could not reach the pod (check the URL and that the pod is running)");
      else this.ev.onState("ended", e.reason || (wasLive ? "connection lost" : `closed (${e.code})`));
    };
  }

  stop(): void {
    this.closedByUs = true;
    if (this.ws?.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: "bye" }));
      } catch {
        /* ignore */
      }
      this.ws.close(1000, "bye");
    } else {
      this.ws?.close();
      this.teardown();
      this.ev.onState("ended", "disconnected");
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    this.mic.setMuted(muted);
    this.sendJson({ type: "mic_muted", muted });
  }

  async setCamera(on: boolean): Promise<void> {
    this.cameraOn = on;
    if (on) await this.startCamera();
    else this.camera.stop(this.selfView);
    this.sendJson({ type: "camera", enabled: on });
  }

  setCameraFps(fps: number): void {
    this.settings.cameraFps = fps;
    if (this.camera.active) this.camera.setFps(fps, this.selfView, (j) => this.sendCamera(j));
  }

  private async startCamera(): Promise<void> {
    try {
      await this.camera.start(this.settings.cameraId, this.settings.cameraFps, this.selfView, (j) => this.sendCamera(j));
    } catch (err) {
      this.cameraOn = false;
      this.ev.onError(`Camera unavailable: ${(err as Error).message}`, false);
    }
  }

  private nowMs(): number {
    return this.t0 ? performance.now() - this.t0 : 0;
  }

  private sendJson(obj: object): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj));
  }

  private sendMic(pcm: Int16Array): void {
    if (!this.live || this.ws?.readyState !== WebSocket.OPEN) return;
    this.ws.send(packMedia(T_MIC, this.nowMs(), new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength)));
  }

  private sendCamera(jpeg: Uint8Array): void {
    if (!this.live || !this.cameraOn || this.ws?.readyState !== WebSocket.OPEN) return;
    // Don't pile camera frames onto a congested uplink; audio matters more.
    if (this.ws.bufferedAmount > 512 * 1024) return;
    this.ws.send(packMedia(T_CAMERA, this.nowMs(), jpeg));
  }

  private ping(): void {
    const id = ++this.pingId;
    this.pings.set(id, performance.now());
    if (this.pings.size > 20) this.pings.delete(this.pings.keys().next().value as number);
    this.sendJson({ type: "ping", id });
  }

  private onMessage(e: MessageEvent): void {
    if (e.data instanceof ArrayBuffer) {
      this.bytesIn += e.data.byteLength;
      if (new DataView(e.data).getUint8(0) !== T_AV) return;
      const chunk = parseAv(e.data);
      this.player.push(chunk.tMs, chunk.audio);
      this.avatar.add(chunk.tMs, chunk.frames);
      return;
    }
    const msg = JSON.parse(e.data as string) as ServerMessage;
    switch (msg.type) {
      case "ready":
        this.live = true;
        this.t0 = performance.now();
        this.avatar.setVideoSize(msg.video.width, msg.video.height);
        this.ev.onReady(msg.persona_name);
        this.ev.onState("live", "live");
        break;
      case "busy":
        this.ev.onError("Another session is already active on this pod.", true);
        break;
      case "status":
        this.ev.onStatus(msg.state, msg.detail ?? "");
        break;
      case "caption":
        this.ev.onCaption(msg.text, msg.final);
        break;
      case "flush":
        this.player.flush(msg.after_t_ms);
        this.avatar.flush(Math.max(msg.after_t_ms, this.player.audibleMs() ?? 0));
        break;
      case "pong": {
        const sent = this.pings.get(msg.id);
        if (sent !== undefined) {
          this.pings.delete(msg.id);
          this.rtt = performance.now() - sent;
          this.ev.onRtt(this.rtt);
        }
        break;
      }
      case "error":
        this.ev.onError(msg.message, msg.fatal);
        break;
    }
  }

  private teardown(): void {
    this.live = false;
    if (this.pingTimer !== undefined) clearInterval(this.pingTimer);
    this.pingTimer = undefined;
    this.mic.stop();
    this.camera.stop(this.selfView);
    this.player.stop();
    this.avatar.clear();
    this.ws = undefined;
  }
}
