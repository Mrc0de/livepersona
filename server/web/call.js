// One call: the WebSocket to the Conductor plus local capture and playback.
import { CameraCapture, MicCapture, Player } from "./media.js";
import { packMedia, parseAv, T_AV, T_CAMERA, T_MIC } from "./protocol.js";
import { sessionUrl } from "./settings.js";
export const CLIENT_VERSION = "0.1.0";
// Close codes the Conductor uses (server/conductor/app.py).
const CLOSE_REASONS = {
    4401: "invalid token (check Settings)",
    4409: "the pod is busy: another session is active",
    4503: "the pod is still starting up; try again in a minute",
};
export class Call {
    settings;
    avatar;
    selfView;
    ev;
    ws;
    mic = new MicCapture();
    camera = new CameraCapture();
    player = new Player();
    pingTimer;
    pingId = 0;
    pings = new Map();
    t0 = 0;
    live = false;
    closedByUs = false;
    muted = false;
    cameraOn = true;
    micLabel = "";
    rtt = 0;
    bytesIn = 0;
    constructor(settings, avatar, selfView, ev) {
        this.settings = settings;
        this.avatar = avatar;
        this.selfView = selfView;
        this.ev = ev;
    }
    get micLevel() {
        return this.mic.level;
    }
    async start() {
        const url = sessionUrl(this.settings.podUrl, this.settings.token);
        this.ev.onState("connecting", "starting audio");
        // Audio first (inside the click gesture), then devices, then the socket.
        await this.player.start(this.settings.speakerId);
        try {
            this.micLabel = await this.mic.start(this.settings.micId, (pcm) => this.sendMic(pcm));
        }
        catch (err) {
            this.ev.onError(`Microphone unavailable: ${err.message}. Continuing without it.`, false);
        }
        if (this.cameraOn)
            await this.startCamera();
        this.ev.onState("connecting", "connecting to pod");
        const ws = new WebSocket(url);
        ws.binaryType = "arraybuffer";
        this.ws = ws;
        ws.onopen = () => {
            this.t0 = performance.now();
            ws.send(JSON.stringify({ type: "hello", client_version: CLIENT_VERSION, camera_fps: this.settings.cameraFps, audio_in_rate: 16000 }));
            if (this.muted)
                ws.send(JSON.stringify({ type: "mic_muted", muted: true }));
            if (!this.cameraOn)
                ws.send(JSON.stringify({ type: "camera", enabled: false }));
            this.pingTimer = window.setInterval(() => this.ping(), 2000);
            this.ping();
        };
        ws.onmessage = (e) => this.onMessage(e);
        ws.onerror = () => undefined; // onclose carries the outcome
        ws.onclose = (e) => {
            const wasLive = this.live;
            this.teardown();
            if (this.closedByUs)
                this.ev.onState("ended", "disconnected");
            else if (CLOSE_REASONS[e.code])
                this.ev.onState("ended", CLOSE_REASONS[e.code]);
            else if (!wasLive && e.code === 1006)
                this.ev.onState("ended", "could not reach the pod (check the URL and that the pod is running)");
            else
                this.ev.onState("ended", e.reason || (wasLive ? "connection lost" : `closed (${e.code})`));
        };
    }
    stop() {
        this.closedByUs = true;
        if (this.ws?.readyState === WebSocket.OPEN) {
            try {
                this.ws.send(JSON.stringify({ type: "bye" }));
            }
            catch {
                /* ignore */
            }
            this.ws.close(1000, "bye");
        }
        else {
            this.ws?.close();
            this.teardown();
            this.ev.onState("ended", "disconnected");
        }
    }
    setMuted(muted) {
        this.muted = muted;
        this.mic.setMuted(muted);
        this.sendJson({ type: "mic_muted", muted });
    }
    async setCamera(on) {
        this.cameraOn = on;
        if (on)
            await this.startCamera();
        else
            this.camera.stop(this.selfView);
        this.sendJson({ type: "camera", enabled: on });
    }
    setCameraFps(fps) {
        this.settings.cameraFps = fps;
        if (this.camera.active)
            this.camera.setFps(fps, this.selfView, (j) => this.sendCamera(j));
    }
    async startCamera() {
        try {
            await this.camera.start(this.settings.cameraId, this.settings.cameraFps, this.selfView, (j) => this.sendCamera(j));
        }
        catch (err) {
            this.cameraOn = false;
            this.ev.onError(`Camera unavailable: ${err.message}`, false);
        }
    }
    nowMs() {
        return this.t0 ? performance.now() - this.t0 : 0;
    }
    sendJson(obj) {
        if (this.ws?.readyState === WebSocket.OPEN)
            this.ws.send(JSON.stringify(obj));
    }
    sendMic(pcm) {
        if (!this.live || this.ws?.readyState !== WebSocket.OPEN)
            return;
        this.ws.send(packMedia(T_MIC, this.nowMs(), new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength)));
    }
    sendCamera(jpeg) {
        if (!this.live || !this.cameraOn || this.ws?.readyState !== WebSocket.OPEN)
            return;
        // Don't pile camera frames onto a congested uplink; audio matters more.
        if (this.ws.bufferedAmount > 512 * 1024)
            return;
        this.ws.send(packMedia(T_CAMERA, this.nowMs(), jpeg));
    }
    ping() {
        const id = ++this.pingId;
        this.pings.set(id, performance.now());
        if (this.pings.size > 20)
            this.pings.delete(this.pings.keys().next().value);
        this.sendJson({ type: "ping", id });
    }
    onMessage(e) {
        if (e.data instanceof ArrayBuffer) {
            this.bytesIn += e.data.byteLength;
            if (new DataView(e.data).getUint8(0) !== T_AV)
                return;
            const chunk = parseAv(e.data);
            this.player.push(chunk.tMs, chunk.audio);
            this.avatar.add(chunk.tMs, chunk.frames);
            return;
        }
        const msg = JSON.parse(e.data);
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
    teardown() {
        this.live = false;
        if (this.pingTimer !== undefined)
            clearInterval(this.pingTimer);
        this.pingTimer = undefined;
        this.mic.stop();
        this.camera.stop(this.selfView);
        this.player.stop();
        this.avatar.clear();
        this.ws = undefined;
    }
}
