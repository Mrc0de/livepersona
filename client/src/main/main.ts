import { app, BrowserWindow, ipcMain, Menu, net, protocol, safeStorage, session, shell } from "electron";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

// Serve the renderer from app://renderer/… : a standard, secure origin, so getUserMedia,
// ES modules and AudioWorklets behave exactly as on https.
protocol.registerSchemesAsPrivileged([
  { scheme: "app", privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true } },
]);
app.commandLine.appendSwitch("autoplay-policy", "no-user-gesture-required");

const RENDERER_DIR = path.join(__dirname, "..", "renderer");
// LIVEPERSONA_CONFIG_DIR overrides the location (used for testing with a throwaway config).
const CONFIG_DIR = process.env.LIVEPERSONA_CONFIG_DIR || path.join(app.getPath("appData"), "LivePersona");
const CONFIG_PATH = path.join(CONFIG_DIR, "config.json");

type Config = Record<string, unknown> & { token?: string; tokenEnc?: string };

function readConfig(): Config {
  let cfg: Config = {};
  try {
    cfg = JSON.parse(readFileSync(CONFIG_PATH, "utf8"));
  } catch {
    return {};
  }
  if (cfg.tokenEnc && safeStorage.isEncryptionAvailable()) {
    try {
      cfg.token = safeStorage.decryptString(Buffer.from(cfg.tokenEnc, "base64"));
    } catch {
      cfg.token = "";
    }
  }
  delete cfg.tokenEnc;
  return cfg;
}

function writeConfig(input: Config): void {
  const cfg: Config = { ...input };
  // Keep the shared secret encrypted at rest (DPAPI on Windows) when possible.
  if (typeof cfg.token === "string" && safeStorage.isEncryptionAvailable()) {
    cfg.tokenEnc = safeStorage.encryptString(cfg.token).toString("base64");
    delete cfg.token;
  }
  mkdirSync(CONFIG_DIR, { recursive: true });
  writeFileSync(CONFIG_PATH, JSON.stringify(cfg, null, 2), "utf8");
}

function createWindow(): void {
  const win = new BrowserWindow({
    width: 1280,
    height: 820,
    minWidth: 760,
    minHeight: 520,
    backgroundColor: "#0d0f13",
    title: "LivePersona",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      backgroundThrottling: false, // keep audio/video smooth when the window is in the background
    },
  });
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//.test(url)) void shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("before-input-event", (_e, input) => {
    if (input.type === "keyDown" && (input.key === "F12" || (input.control && input.shift && input.key.toLowerCase() === "i"))) {
      win.webContents.toggleDevTools();
    }
  });
  void win.loadURL("app://renderer/index.html");
}

app.whenReady().then(() => {
  Menu.setApplicationMenu(null);

  protocol.handle("app", (request) => {
    const url = new URL(request.url);
    const rel = decodeURIComponent(url.pathname).replace(/^\/+/, "");
    const file = path.normalize(path.join(RENDERER_DIR, rel));
    if (!file.startsWith(RENDERER_DIR)) {
      return new Response("forbidden", { status: 403 });
    }
    return net.fetch(pathToFileURL(file).toString());
  });

  const allowed = new Set(["media", "speaker-selection", "clipboard-sanitized-write"]);
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) => callback(allowed.has(permission)));
  session.defaultSession.setPermissionCheckHandler((_wc, permission) => allowed.has(permission));

  ipcMain.handle("config:get", () => readConfig());
  ipcMain.handle("config:set", (_e, cfg: Config) => writeConfig(cfg));
  ipcMain.handle("config:path", () => CONFIG_PATH);

  createWindow();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on("window-all-closed", () => app.quit());
