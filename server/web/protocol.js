// Binary framing shared with the Conductor (docs/PROTOCOL.md).
export const T_MIC = 0x01;
export const T_CAMERA = 0x02;
export const T_AV = 0x10;
const HEADER = 9;
export function packMedia(type, tMs, payload) {
    const buf = new ArrayBuffer(HEADER + payload.byteLength);
    const view = new DataView(buf);
    view.setUint8(0, type);
    view.setBigUint64(1, BigInt(Math.max(0, Math.floor(tMs))), true);
    new Uint8Array(buf, HEADER).set(payload);
    return buf;
}
export function parseAv(buf) {
    const view = new DataView(buf);
    if (view.getUint8(0) !== T_AV)
        throw new Error(`not an av chunk: ${view.getUint8(0)}`);
    const tMs = Number(view.getBigUint64(1, true));
    let off = HEADER;
    const audioLen = view.getUint32(off, true);
    off += 4;
    // Copy: the audio starts at an odd byte offset, which Int16Array can't view directly.
    const audio = new Int16Array(buf.slice(off, off + audioLen));
    off += audioLen;
    const n = view.getUint8(off);
    off += 1;
    const frames = [];
    for (let i = 0; i < n; i++) {
        const len = view.getUint32(off, true);
        off += 4;
        frames.push(new Uint8Array(buf, off, len));
        off += len;
    }
    return { tMs, audio, frames };
}
