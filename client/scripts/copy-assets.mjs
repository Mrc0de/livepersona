// Copies non-TS renderer assets into dist/renderer, then mirrors the renderer into
// ../server/web so the Conductor can serve the same client at /debug/ for browser testing.
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "src", "renderer");
const out = join(root, "dist", "renderer");

function copyAssets(dir, rel = "") {
  for (const name of readdirSync(join(dir, rel))) {
    const relPath = join(rel, name);
    const full = join(dir, relPath);
    if (statSync(full).isDirectory()) {
      copyAssets(dir, relPath);
    } else if (!name.endsWith(".ts")) {
      mkdirSync(dirname(join(out, relPath)), { recursive: true });
      cpSync(full, join(out, relPath));
    }
  }
}

copyAssets(src);

const serverWeb = join(root, "..", "server", "web");
if (existsSync(join(root, "..", "server"))) {
  rmSync(serverWeb, { recursive: true, force: true });
  cpSync(out, serverWeb, { recursive: true });
  console.log(`renderer mirrored to ${serverWeb}`);
}
console.log("assets copied");
