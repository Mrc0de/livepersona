// Binary framing shared with the Conductor (docs/PROTOCOL.md).

export const T_MIC = 0x01;
export const T_CAMERA = 0x02;
export const T_AV = 0x10;
const HEADER = 9;

export function packMedia(type: number, tMs: number, payload: Uint8Array): ArrayBuffer {
  const buf = new ArrayBuffer(HEADER + payload.byteLength);
  const view = new DataView(buf);
  view.setUint8(0, type);
  view.setBigUint64(1, BigInt(Math.max(0, Math.floor(tMs))), true);
  new Uint8Array(buf, HEADER).set(payload);
  return buf;
}

export interface AvChunk {
  tMs: number;
  audio: Int16Array; // 24 kHz mono
  frames: Uint8Array[]; // JPEGs, frame i shown at tMs + i * 40
}

export function parseAv(buf: ArrayBuffer): AvChunk {
  const view = new DataView(buf);
  if (view.getUint8(0) !== T_AV) throw new Error(`not an av chunk: ${view.getUint8(0)}`);
  const tMs = Number(view.getBigUint64(1, true));
  let off = HEADER;
  const audioLen = view.getUint32(off, true);
  off += 4;
  // Copy: the audio starts at an odd byte offset, which Int16Array can't view directly.
  const audio = new Int16Array(buf.slice(off, off + audioLen));
  off += audioLen;
  const n = view.getUint8(off);
  off += 1;
  const frames: Uint8Array[] = [];
  for (let i = 0; i < n; i++) {
    const len = view.getUint32(off, true);
    off += 4;
    frames.push(new Uint8Array(buf, off, len));
    off += len;
  }
  return { tMs, audio, frames };
}

export type ServerMessage =
  | { type: "ready"; persona_name: string; video: { width: number; height: number; fps: number }; audio_out_rate: number }
  | { type: "busy" }
  | { type: "status"; state: string; detail?: string }
  | { type: "caption"; text: string; final: boolean }
  | { type: "flush"; after_t_ms: number }
  | { type: "pong"; id: number; server_ms: number }
  | { type: "error"; code: string; message: string; fatal: boolean };
