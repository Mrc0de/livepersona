import { contextBridge, ipcRenderer } from "electron";

contextBridge.exposeInMainWorld("livepersona", {
  getConfig: () => ipcRenderer.invoke("config:get"),
  setConfig: (cfg: unknown) => ipcRenderer.invoke("config:set", cfg),
  configPath: () => ipcRenderer.invoke("config:path"),
});
