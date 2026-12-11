// Settings persistence: %APPDATA%/LivePersona/config.json in the desktop app (via the
// preload bridge), localStorage when the same UI runs in a browser at /debug/.
export const DEFAULTS = {
    podUrl: "",
    token: "",
    micId: "",
    cameraId: "",
    speakerId: "",
    cameraFps: 2,
    captions: true,
};
export const bridge = window.livepersona;
const LS_KEY = "livepersona.settings";
export async function loadSettings() {
    let stored = {};
    if (bridge) {
        stored = await bridge.getConfig();
    }
    else {
        try {
            stored = JSON.parse(localStorage.getItem(LS_KEY) || "{}");
        }
        catch {
            stored = {};
        }
        // In the browser debug client, default to the Conductor that served the page.
        if (!stored.podUrl && location.protocol.startsWith("http"))
            stored.podUrl = location.origin;
    }
    const s = { ...DEFAULTS, ...stored };
    s.cameraFps = clampFps(Number(s.cameraFps));
    return s;
}
export async function saveSettings(s) {
    if (bridge)
        await bridge.setConfig(s);
    else
        localStorage.setItem(LS_KEY, JSON.stringify(s));
}
export function clampFps(v) {
    return Number.isFinite(v) ? Math.min(5, Math.max(1, Math.round(v))) : 2;
}
/**
 * Accepts any of:  abc123xyz (RunPod pod id) · https://abc123xyz-8800.proxy.runpod.net ·
 * wss://host/session · localhost:8800  → wss://…/session?token=…
 */
export function sessionUrl(podUrl, token) {
    let raw = podUrl.trim();
    if (!raw)
        throw new Error("Set the pod URL in Settings first.");
    if (/^[a-z0-9]{6,}$/i.test(raw))
        raw = `https://${raw}-8800.proxy.runpod.net`;
    if (!/^[a-z]+:\/\//i.test(raw)) {
        const local = /^(localhost|127\.0\.0\.1|\[::1\])(:|$)/.test(raw);
        raw = `${local ? "http" : "https"}://${raw}`;
    }
    const url = new URL(raw);
    if (url.protocol === "http:")
        url.protocol = "ws:";
    else if (url.protocol === "https:")
        url.protocol = "wss:";
    if (url.pathname === "/" || url.pathname === "" || url.pathname.startsWith("/debug"))
        url.pathname = "/session";
    url.search = "";
    url.searchParams.set("token", token);
    return url.toString();
}
