import { AvatarView } from "./avatar.js";
import { Call, CallState } from "./call.js";
import { bridge, clampFps, loadSettings, saveSettings, Settings } from "./settings.js";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const stage = $("stage");
const canvas = $<HTMLCanvasElement>("avatar");
const selfView = $<HTMLVideoElement>("self");
const captionsEl = $("captions");
const toastEl = $("toast");
const dot = $("dot");
const stateEl = $("state");
const personaEl = $("persona-name");
const connectBtn = $<HTMLButtonElement>("connect");
const muteBtn = $<HTMLButtonElement>("mute");
const camBtn = $<HTMLButtonElement>("cam");
const ccBtn = $<HTMLButtonElement>("cc");
const splashTitle = $("splash-title");
const splashText = $("splash-text");
const splashMark = $("splash-mark");

const avatar = new AvatarView(canvas);
let settings: Settings = await loadSettings();
let call: Call | null = null;
let muted = false;
let cameraOn = true;
let personaName = "";
let captionText = "";
let captionTimer: number | undefined;
let toastTimer: number | undefined;

// ------------------------------------------------------------------ UI helpers
function toast(message: string, isError = false, ms = 5000): void {
  toastEl.textContent = message;
  toastEl.classList.toggle("error", isError);
  toastEl.classList.add("show");
  if (toastTimer !== undefined) clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toastEl.classList.remove("show"), ms);
}

const STATE_TEXT: Record<string, string> = {
  connecting_brain: "Starting the brain…",
  loading_face: "Warming up the face…",
  rollover: "Live (refreshing the brain session)",
  live: "Live",
  error: "Error",
};

function setUiState(state: CallState, detail = ""): void {
  stage.classList.toggle("live", state === "live");
  stage.classList.toggle("connecting", state === "connecting");
  dot.className = "dot " + (state === "live" ? "live" : state === "connecting" ? "connecting" : "");
  connectBtn.textContent = state === "idle" || state === "ended" ? "Connect" : "Hang up";
  connectBtn.classList.toggle("hangup", state === "live" || state === "connecting");
  if (state === "connecting") {
    stateEl.textContent = detail ? capitalize(detail) + "…" : "Connecting…";
    splashText.textContent = stateEl.textContent;
  } else if (state === "live") {
    stateEl.textContent = "Live";
  } else {
    stateEl.textContent = state === "ended" ? capitalize(detail || "Disconnected") : "Not connected";
    splashText.innerHTML = settings.podUrl ? "Press <strong>Connect</strong> to start a call." : "Open <strong>Settings</strong> and enter your pod URL and token.";
    if (state === "ended" && detail && detail !== "disconnected") toast(capitalize(detail), true);
    setCaption("", true);
  }
}

function capitalize(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function setPersona(name: string): void {
  personaName = name;
  personaEl.textContent = name;
  splashTitle.textContent = name || "LivePersona";
  splashMark.textContent = name ? name.charAt(0).toUpperCase() : "LP";
  document.title = name ? `LivePersona — ${name}` : "LivePersona";
}

function setCaption(text: string, final: boolean): void {
  if (captionTimer !== undefined) clearTimeout(captionTimer);
  captionsEl.textContent = text;
  captionsEl.classList.toggle("show", !!text);
  if (final && text) captionTimer = window.setTimeout(() => captionsEl.classList.remove("show"), 3500);
}

function applyToggles(): void {
  muteBtn.classList.toggle("active-off", muted);
  muteBtn.setAttribute("aria-pressed", String(muted));
  camBtn.classList.toggle("active-off", !cameraOn);
  camBtn.setAttribute("aria-pressed", String(!cameraOn));
  selfView.classList.toggle("on", cameraOn);
  ccBtn.setAttribute("aria-pressed", String(settings.captions));
  captionsEl.classList.toggle("off", !settings.captions);
}

// ------------------------------------------------------------------ call control
async function connect(): Promise<void> {
  if (!settings.podUrl || !settings.token) {
    toast("Enter the pod URL and token first.");
    await openSettings();
    return;
  }
  const c = new Call({ ...settings }, avatar, selfView, {
    onState: (state, detail) => {
      if (c !== call) return;
      setUiState(state, detail);
      if (state === "ended") call = null;
    },
    onStatus: (state, detail) => {
      if (c !== call) return;
      if (state === "error") return; // the error message follows
      const text = STATE_TEXT[state] ?? state;
      if (state === "live" || state === "rollover") stateEl.textContent = text;
      else setUiState("connecting", text.replace(/…$/, ""));
      if (detail && state !== "live") console.info(`[status] ${state}: ${detail}`);
    },
    onReady: (name) => setPersona(name),
    onCaption: (text, final) => {
      if (final) {
        setCaption(captionText, true);
        captionText = "";
      } else {
        captionText += text;
        setCaption(captionText.length > 220 ? "…" + captionText.slice(-220) : captionText, false);
      }
    },
    onError: (message, fatal) => toast(message, true, fatal ? 9000 : 5000),
    onRtt: () => undefined,
  });
  c.muted = muted;
  c.cameraOn = cameraOn;
  call = c;
  setUiState("connecting");
  try {
    await c.start();
    cameraOn = c.cameraOn;
    applyToggles();
  } catch (err) {
    if (call === c) {
      call = null;
      c.stop();
      setUiState("ended", (err as Error).message);
    }
  }
}

connectBtn.onclick = () => {
  if (call) call.stop();
  else void connect();
};

function toggleMute(): void {
  muted = !muted;
  call?.setMuted(muted);
  applyToggles();
}
function toggleCamera(): void {
  cameraOn = !cameraOn;
  void call?.setCamera(cameraOn).then(() => {
    if (call && !call.cameraOn) cameraOn = false;
    applyToggles();
  });
  applyToggles();
}
function toggleCaptions(): void {
  settings.captions = !settings.captions;
  applyToggles();
  void saveSettings(settings);
}
muteBtn.onclick = toggleMute;
camBtn.onclick = toggleCamera;
ccBtn.onclick = toggleCaptions;

document.addEventListener("keydown", (e) => {
  if ((e.target as HTMLElement).closest("input, select, textarea, dialog") || e.ctrlKey || e.altKey || e.metaKey) return;
  const k = e.key.toLowerCase();
  if (k === "m") toggleMute();
  else if (k === "v") toggleCamera();
  else if (k === "c") toggleCaptions();
});

// ------------------------------------------------------------------ render + stats loop
let lastStats = 0;
function frame(now: number): void {
  if (call) {
    avatar.tick(call.player.audibleMs());
    $("mic-level").style.width = `${Math.min(100, call.micLevel * 400)}%`;
    if (now - lastStats > 500) {
      lastStats = now;
      const st = call.player.state;
      $("rtt").textContent = call.rtt ? `${Math.round(call.rtt)} ms` : "—";
      $("buf").textContent = st ? `buf ${Math.round(st.bufferedMs)} ms (+${Math.round(st.targetMs)})` : "—";
      $("fps").textContent = `${avatar.fps} fps`;
    }
  } else if (now - lastStats > 500) {
    lastStats = now;
    $("mic-level").style.width = "0";
    for (const id of ["rtt", "buf", "fps"]) $(id).textContent = "—";
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// ------------------------------------------------------------------ settings dialog
const dlg = $<HTMLDialogElement>("settings");
const sPod = $<HTMLInputElement>("s-pod");
const sToken = $<HTMLInputElement>("s-token");
const sMic = $<HTMLSelectElement>("s-mic");
const sCam = $<HTMLSelectElement>("s-cam");
const sSpk = $<HTMLSelectElement>("s-spk");
const sFps = $<HTMLInputElement>("s-fps");
const sFpsOut = $<HTMLOutputElement>("s-fps-out");
const sCc = $<HTMLInputElement>("s-cc");

async function fillDevices(): Promise<void> {
  let devices = await navigator.mediaDevices.enumerateDevices();
  if (!call && devices.some((d) => d.kind !== "audiooutput" && !d.label)) {
    // Labels are hidden until media access has been granted once.
    try {
      const s = await navigator.mediaDevices.getUserMedia({ audio: true, video: true });
      s.getTracks().forEach((t) => t.stop());
      devices = await navigator.mediaDevices.enumerateDevices();
    } catch {
      /* leave unlabeled */
    }
  }
  const fill = (sel: HTMLSelectElement, kind: MediaDeviceKind, current: string) => {
    sel.innerHTML = "";
    sel.add(new Option("System default", ""));
    devices
      .filter((d) => d.kind === kind && d.deviceId && d.deviceId !== "default" && d.deviceId !== "communications")
      .forEach((d, i) => sel.add(new Option(d.label || `${kind} ${i + 1}`, d.deviceId)));
    sel.value = [...sel.options].some((o) => o.value === current) ? current : "";
  };
  fill(sMic, "audioinput", settings.micId);
  fill(sCam, "videoinput", settings.cameraId);
  fill(sSpk, "audiooutput", settings.speakerId);
}

async function openSettings(): Promise<void> {
  sPod.value = settings.podUrl;
  sToken.value = settings.token;
  sToken.type = "password";
  sFps.value = String(settings.cameraFps);
  sFpsOut.textContent = String(settings.cameraFps);
  sCc.checked = settings.captions;
  $("s-path").textContent = bridge ? `Saved to ${await bridge.configPath()}` : "Saved in this browser (debug client).";
  dlg.showModal();
  await fillDevices();
}

$("settings-btn").onclick = () => void openSettings();
$("s-cancel").onclick = () => dlg.close();
$("s-token-show").onclick = () => {
  sToken.type = sToken.type === "password" ? "text" : "password";
};
sFps.oninput = () => (sFpsOut.textContent = sFps.value);

$<HTMLFormElement>("settings-form").onsubmit = async (e) => {
  e.preventDefault();
  const prev = settings;
  settings = {
    podUrl: sPod.value.trim(),
    token: sToken.value.trim(),
    micId: sMic.value,
    cameraId: sCam.value,
    speakerId: sSpk.value,
    cameraFps: clampFps(Number(sFps.value)),
    captions: sCc.checked,
  };
  await saveSettings(settings);
  dlg.close();
  applyToggles();
  if (call) {
    if (settings.cameraFps !== prev.cameraFps) call.setCameraFps(settings.cameraFps);
    if (settings.speakerId !== prev.speakerId) void call.player.setSink(settings.speakerId);
    if (settings.micId !== prev.micId || settings.cameraId !== prev.cameraId || settings.podUrl !== prev.podUrl || settings.token !== prev.token) {
      toast("New device / pod settings apply on the next call.");
    }
  } else {
    setUiState("idle");
  }
};

// Console helper for troubleshooting:  lpDebug()
(window as unknown as { lpDebug: () => object }).lpDebug = () => ({
  live: !!call,
  rttMs: call?.rtt,
  bytesIn: call?.bytesIn,
  player: call?.player.state,
  audibleMs: call?.player.audibleMs(),
  framesDecoded: avatar.decoded,
  framesDropped: avatar.dropped,
  fps: avatar.fps,
});

// ------------------------------------------------------------------ boot
setPersona("");
applyToggles();
setUiState("idle");
if (!settings.podUrl || !settings.token) void openSettings();
