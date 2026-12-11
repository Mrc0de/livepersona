// Avatar frames: decoded off the main thread (createImageBitmap) and shown when the
// audio clock reaches their timestamp. Frames more than 80 ms late are dropped.
const LATE_MS = 80;
export class AvatarView {
    canvas;
    frames = [];
    current;
    g;
    aspect = 16 / 9;
    drawnTimes = [];
    dropped = 0;
    decoded = 0;
    constructor(canvas) {
        this.canvas = canvas;
        this.g = canvas.getContext("2d", { alpha: false });
        new ResizeObserver(() => this.resize()).observe(canvas);
        this.resize();
    }
    setVideoSize(w, h) {
        this.aspect = w / h;
        this.resize();
    }
    add(tMs, jpegs) {
        jpegs.forEach((jpeg, i) => {
            const t = tMs + i * 40;
            createImageBitmap(new Blob([jpeg], { type: "image/jpeg" }))
                .then((bmp) => {
                this.decoded++;
                // Keep sorted by t; decodes can resolve out of order.
                let k = this.frames.length;
                while (k > 0 && this.frames[k - 1].t > t)
                    k--;
                this.frames.splice(k, 0, { t, bmp });
                while (this.frames.length > 150)
                    this.frames.shift().bmp.close();
            })
                .catch(() => undefined);
        });
    }
    flush(afterT) {
        this.frames = this.frames.filter((f) => {
            if (f.t > afterT) {
                f.bmp.close();
                return false;
            }
            return true;
        });
    }
    clear() {
        this.frames.forEach((f) => f.bmp.close());
        this.frames = [];
        this.current?.bmp.close();
        this.current = undefined;
        this.g.fillStyle = "#0d0f13";
        this.g.fillRect(0, 0, this.canvas.width, this.canvas.height);
    }
    /** Call every animation frame with the audible session time. */
    tick(playheadMs) {
        if (playheadMs === null)
            return;
        let next;
        while (this.frames.length && this.frames[0].t <= playheadMs) {
            const f = this.frames.shift();
            if (next) {
                // Superseded before it could be shown.
                if (playheadMs - next.t > LATE_MS)
                    this.dropped++;
                next.bmp.close();
            }
            next = f;
        }
        if (!next)
            return;
        if (playheadMs - next.t > LATE_MS && this.frames.length) {
            this.dropped++;
            next.bmp.close();
            return;
        }
        this.current?.bmp.close();
        this.current = next;
        this.draw();
        const now = performance.now();
        this.drawnTimes.push(now);
        while (this.drawnTimes.length && now - this.drawnTimes[0] > 1000)
            this.drawnTimes.shift();
    }
    get fps() {
        return this.drawnTimes.length;
    }
    resize() {
        const dpr = window.devicePixelRatio || 1;
        const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
        const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
        }
        this.draw();
    }
    draw() {
        const { width: cw, height: ch } = this.canvas;
        this.g.fillStyle = "#0d0f13";
        this.g.fillRect(0, 0, cw, ch);
        if (!this.current)
            return;
        const bmp = this.current.bmp;
        const aspect = bmp.width / bmp.height || this.aspect;
        let w = cw;
        let h = cw / aspect;
        if (h > ch) {
            h = ch;
            w = ch * aspect;
        }
        this.g.imageSmoothingQuality = "high";
        this.g.drawImage(bmp, (cw - w) / 2, (ch - h) / 2, w, h);
    }
}
