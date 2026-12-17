/* 3D signer with optional portrait and articulated arms.
 *  - Portrait (signer/portrait.js) MakeHuman character following the two wrists
 *
 *  - HandRig (signer/rig.js)     a skinned hand mesh driven by the 21 landmarks of each hand
 *  - Sleeves (signer/sleeves.js) a cloth forearm behind each hand
 *  - blendPose                   joint interpolation + bone-length re-projection (forward kinematics),
 *                                so fingers never shrink or stretch while moving between letters
 *  - Avatar                      scene, lighting, camera presets, the letter timeline, contact markers
 *
 * Each pose is shown exactly as the landmarks give it: the left- or right-hand mesh is chosen from the
 * hand's real geometry (pose.chir), nothing is mirrored. A hand that is not needed rests BELOW the
 * frame and rises when the next letter needs it.
 */
import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';
import { RoomEnvironment } from '/static/vendor/RoomEnvironment.js';
import { HandRig, loadHandModel } from '/static/js/signer/rig.js';
import { Portrait, PORTRAIT_VIEWS, studio } from '/static/js/signer/portrait.js';
import { articulate } from '/static/js/signer/motion.js';
import { Sleeves } from '/static/js/signer/sleeves.js';

const PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19];
const SKINS = { light: 0xf0c6a4, medium: 0xcf9870, deep: 0x8a5738 };
const V = (x, y, z) => new THREE.Vector3(x, y, z);
// Minimum-jerk timing gives zero velocity and acceleration at each held pose.
const ease = t => t ** 3 * (10 + t * (6 * t - 15));
const flat = pts => Float32Array.from(pts.flat());

/* where the signing space sits, and where a resting hand waits (below the frame) */
const SPACE_TWO = [0, -3.3, 2.0];
const SPACE_ONE = [0.1, -4.1, 2.0];
const WAIT = [[-2.2, -11.5, 0.8], [2.2, -11.5, 0.8]];

const VIEWS = {   // position, target, fov
    front: { p: [0, -3.0, 12.2], t: [0, -3.3, 2.0], fov: 36 },
    close: { p: [0, -3.1, 8.8], t: [0, -3.3, 2.0], fov: 36 },
    side: { p: [6.8, -2.8, 8.3], t: [0, -3.3, 2.0], fov: 36 },
    above: { p: [0, 5.2, 9.5], t: [0, -3.6, 2.2], fov: 36 },
    thumb: { p: [-0.1, -3.0, 11.2], t: [-0.1, -3.2, 2.0], fov: 36 },
};

/* ---------------------------------------------------------------- pose maths */
export function blendPose(A, B, t) {
    const P = new Float32Array(63);
    for (let i = 0; i < 63; i++) P[i] = A[i] + (B[i] - A[i]) * t;
    const out = new Float32Array(63);
    out[0] = P[0]; out[1] = P[1]; out[2] = P[2];
    for (let j = 1; j < 21; j++) {
        const p = PARENT[j];
        let dx = P[3 * j] - P[3 * p], dy = P[3 * j + 1] - P[3 * p + 1], dz = P[3 * j + 2] - P[3 * p + 2];
        let n = Math.hypot(dx, dy, dz);
        if (n < 1e-6) { dx = A[3 * j] - A[3 * p]; dy = A[3 * j + 1] - A[3 * p + 1]; dz = A[3 * j + 2] - A[3 * p + 2]; n = Math.hypot(dx, dy, dz) || 1; }
        const la = Math.hypot(A[3 * j] - A[3 * p], A[3 * j + 1] - A[3 * p + 1], A[3 * j + 2] - A[3 * p + 2]);
        const lb = Math.hypot(B[3 * j] - B[3 * p], B[3 * j + 1] - B[3 * p + 1], B[3 * j + 2] - B[3 * p + 2]);
        const len = la + (lb - la) * t;
        out[3 * j] = out[3 * p] + dx / n * len;
        out[3 * j + 1] = out[3 * p + 1] + dy / n * len;
        out[3 * j + 2] = out[3 * p + 2] + dz / n * len;
    }
    return out;
}
const shift = (P, o) => { const Q = new Float32Array(63); for (let i = 0; i < 63; i++) Q[i] = P[i] + o[i % 3]; return Q; };
const place = (P, wrist) => {                         // translate so the wrist sits at `wrist`
    const Q = new Float32Array(63);
    for (let j = 0; j < 21; j++) { Q[3 * j] = P[3 * j] - P[0] + wrist[0]; Q[3 * j + 1] = P[3 * j + 1] - P[1] + wrist[1]; Q[3 * j + 2] = P[3 * j + 2] - P[2] + wrist[2]; }
    return Q;
};
const withChir = (pose, chir) => { pose.chir = chir; return pose; };

/* -------------------------------------------------------------------- Avatar */
export class Avatar {
    constructor(canvas, opts = {}) {
        this.canvas = canvas; this.opts = opts;
        this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: !opts.background, preserveDrawingBuffer: !!opts.preserve });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.shadowMap.enabled = true; this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        this.renderer.toneMapping = THREE.ACESFilmicToneMapping; this.renderer.toneMappingExposure = 1.0;
        this.renderer.outputColorSpace = THREE.SRGBColorSpace;
        this.scene = new THREE.Scene();
        if (opts.background) this.scene.background = new THREE.Color(opts.background);
        const pm = new THREE.PMREMGenerator(this.renderer);
        this.scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
        this.camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
        const key = new THREE.DirectionalLight(0xfff1e0, 2.4); key.position.set(5, 8, 10); key.castShadow = true;
        key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 5; key.shadow.bias = -0.0004;
        Object.assign(key.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 1, far: 40 });
        this.scene.add(key);
        this.key = key;
        const rim = new THREE.DirectionalLight(0x9fc4ff, 1.1); rim.position.set(-7, 4, -6); this.scene.add(rim);
        this.scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x2a2030, 0.5));
        if (!opts.noControls) {
            this.controls = new OrbitControls(this.camera, canvas);
            this.controls.enableDamping = true; this.controls.minDistance = 3; this.controls.maxDistance = 26;
            this.controls.maxPolarAngle = Math.PI * 0.62; this.controls.enablePan = false;
        }
        this.mats = {
            skin: new THREE.MeshStandardMaterial({ color: SKINS.medium, roughness: 0.5, metalness: 0.0, envMapIntensity: 0.9 }),
            cloth: new THREE.MeshStandardMaterial({ color: 0x0e5a5f, roughness: 0.85, metalness: 0.0 }),
            trim: new THREE.MeshStandardMaterial({ color: 0xd9962a, roughness: 0.6, metalness: 0.1 }),
            hair: new THREE.MeshStandardMaterial({ color: 0x15110f, roughness: 0.55, metalness: 0.0 }),
        };
        this.smooth = true;
        this.useTouched = true; this.showSkeleton = false; this.showMarkers = !opts.portrait;
        this.cur = null; this.seq = null; this.speed = 1; this.marks = []; this.running = false;
        this.view = 'front';
        this.portraits = new Map();
        this.skin = 'medium';
        this.outfit = 'teal';
        if (opts.portrait && this.controls) {
            canvas.addEventListener('pointermove', e => {
                if (!this.portrait || e.buttons) return;
                const r = canvas.getBoundingClientRect();
                this.portrait.target.set((e.clientX - r.left) * 2 / r.width - 1, 1 - (e.clientY - r.top) * 2 / r.height);
            });
            canvas.addEventListener('pointerleave', () => this.portrait?.target.set(0, 0));
        }
    }

    async load(url = '/static/data/poses.json') {
        const [d, ...models] = await Promise.all([fetch(url).then(r => r.json()), loadHandModel('left'), loadHandModel('right'), loadHandModel('left'), loadHandModel('right')]);
        this.poses = d.letters; this.meta = d.meta;
        if (this.opts.digits) {
            const digits = await fetch('/static/data/digits.json').then(r => r.json()).catch(() => null);
            if (digits) Object.assign(this.poses, digits);
        }
        // every slot owns a right-type and a left-type hand; the one matching the pose's real geometry is shown
        const type = rg => (rg.handed > 0 ? 1 : -1);
        this.rigs = [0, 1].map(i => {
            const pair = [new HandRig(models[2 * i], this.mats.skin), new HandRig(models[2 * i + 1], this.mats.skin)];
            const byType = {}; pair.forEach(rg => { byType[type(rg)] = rg; this.scene.add(rg.root); });
            return byType;
        });
        this.sleeves = new Sleeves(this.scene, this.mats);
        const mk = () => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(40 * 6), 3));
            return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x62beb5, depthTest: false, transparent: true })); };
        this.skel = [mk(), mk()]; this.skel.forEach(s => { s.visible = false; s.renderOrder = 10; s.frustumCulled = false; this.scene.add(s); });
        const mg = new THREE.SphereGeometry(0.075, 16, 12);
        for (let i = 0; i < 4; i++) {
            const m = new THREE.Mesh(mg, new THREE.MeshBasicMaterial({ color: 0xefb03a, transparent: true, opacity: 0.95, depthTest: false }));
            m.visible = false; m.renderOrder = 11; this.scene.add(m); this.marks.push(m);
        }
        this.setView('front');
        this.cur = this.restPose();
        this.apply(this.cur);
        if (this.opts.portrait) await this.setSigner(this.opts.portrait);
        return this;
    }

    async setSigner(id) {
        this.requested = id;
        let next = null;
        if (id !== 'hands') {
            if (!this.portraits.has(id)) {
                this.portraits.set(id, Portrait.load(id).then(p => {
                    p.group.visible = false;
                    this.scene.add(p.group);
                    return p;
                }));
            }
            try { next = await this.portraits.get(id); }
            catch (error) {
                this.portraits.delete(id);
                if (this.requested !== id) return;
                console.warn('Portrait unavailable', error);
                id = 'hands';
            }
        }
        if (next && this.requested !== id) return;
        if (this.portrait) this.portrait.group.visible = false;
        this.signer = id;
        this.portrait = next;
        if (next) {
            next.group.visible = true;
            this.backdrop ??= studio();
            this.setOutfit(this.outfit);
        }
        this.scene.background = next ? this.backdrop : null;
        this.sleeves.group.visible = !next;
        this.key.shadow.intensity = next ? .38 : 1;
        this.key.intensity = next ? 1.75 : 2.4;
        this.mats.skin.envMapIntensity = next ? .55 : .9;
        this.setSkin(this.skin);
        if (this.controls) {
            this.controls.minAzimuthAngle = next ? -1.2 : -Infinity;
            this.controls.maxAzimuthAngle = next ? 1.2 : Infinity;
            this.controls.minPolarAngle = next ? .72 : 0;
            this.controls.maxPolarAngle = next ? 1.82 : Math.PI * .62;
            this.controls.minDistance = next ? 6 : 3;
            this.controls.maxDistance = next ? 15.6 : 26;
        }
        this.setView(this.view);
        this.apply(this.cur, this.currentMarks);
    }

    setOutfit(name) {
        this.outfit = name;
        const colors = { teal: 0x0c5051, plum: 0x702448, blue: 0x283c70 };
        if (this.portrait) this.portrait.knit.color.setHex(colors[name]);
    }

    setSkin(name) {
        this.skin = name;
        this.mats.skin.color.setHex(this.portrait?.skin ?? SKINS[name] ?? SKINS.medium);
    }

    /** camera presets: 'front' | 'close' | 'above' */
    setView(name) {
        const v = this.portrait ? PORTRAIT_VIEWS[name] : VIEWS[name] || VIEWS.front;
        this.view = name;
        this.camera.position.set(...v.p); this.camera.fov = v.fov; this.camera.updateProjectionMatrix();
        if (this.controls) { this.controls.target.set(...v.t); this.controls.update(); } else this.camera.lookAt(...v.t);
    }

    /* --- poses (world coordinates; slot 0 = the hand on the viewer's left) --- */
    restPose() {
        const r = this.poses._rest.raw;                         // [left-type, right-type] relative to the wrist
        return withChir([place(flat(r[1]), WAIT[0]), place(flat(r[0]), WAIT[1])], [1, -1]);      // waiting below the frame
    }
    info(letter) { return this.poses[letter]; }
    poseFor(letter) {
        const L = this.poses[letter]; if (!L) return this.restPose();
        const arr = this.useTouched ? L.touched : L.raw;
        if (L.hands === 2) return withChir([shift(flat(arr[0]), SPACE_TWO), shift(flat(arr[1]), SPACE_TWO)], L.chir);
        return withChir([shift(flat(arr[0]), SPACE_ONE), this.restPose()[1]], [L.chir[0], -1]);   // one hand signs, the other waits below
    }
    contactsFor(letter, pose) {
        const L = this.poses[letter]; if (!L || L.hands !== 2 || !this.useTouched) return [];
        return L.contacts.map(c => V(
            (pose[0][3 * c.a] + pose[1][3 * c.b]) / 2, (pose[0][3 * c.a + 1] + pose[1][3 * c.b + 1]) / 2,
            (pose[0][3 * c.a + 2] + pose[1][3 * c.b + 2]) / 2));
    }

    apply(pose, marks = []) {
        this.cur = pose;
        this.currentMarks = marks;
        const chir = pose.chir || [1, -1];
        if (this.portrait) this.portrait.pose(pose);
        pose.forEach((P, i) => {
            const on = chir[i] > 0 ? 1 : -1;
            this.rigs[i][on].root.visible = true; this.rigs[i][-on].root.visible = false;
            this.rigs[i][on].pose(P, this.portrait?.arms[i].direction);
        });
        if (!this.portrait) this.sleeves.update(pose);
        this.skel.forEach((s, i) => {
            s.visible = this.showSkeleton; if (!s.visible) return;
            const a = s.geometry.attributes.position; let k = 0;
            for (let j = 1; j < 21; j++) { const p = PARENT[j]; a.setXYZ(k++, pose[i][3 * p], pose[i][3 * p + 1], pose[i][3 * p + 2]); a.setXYZ(k++, pose[i][3 * j], pose[i][3 * j + 1], pose[i][3 * j + 2]); }
            a.needsUpdate = true; s.geometry.setDrawRange(0, 40);
        });
        this.marks.forEach((m, i) => { const v = this.showMarkers ? marks[i] : null; m.visible = !!v; if (v) m.position.copy(v); });
    }

    // Keep each hand on its own rig when the image-left wrist changes sides.
    // The world coordinates and the original contact indices stay unchanged.
    motionPose(pose, ch) {
        if (!this.smooth || pose.chir[0] !== -1) return pose;
        if (this.info(ch).hands === 1)
            return withChir([this.restPose()[0], pose[0]], [1, -1]);
        if (pose.chir[1] === 1) return withChir([pose[1], pose[0]], [1, -1]);
        return pose;
    }

    transition(from, to, t) {
        const chir = [...from.chir];
        const hands = from.map((p, i) => {
            const q = to[i], side = i ? 1 : -1;
            if (!this.smooth) {
                chir[i] = t < .5 ? from.chir[i] : to.chir[i];
                return blendPose(p, q, ease(t));
            }
            if (from.chir[i] !== to.chir[i]) {
                // Change mesh only below the frame. Never interpolate through a reflected palm.
                const leaving = t < .5;
                chir[i] = leaving ? from.chir[i] : to.chir[i];
                const hand = leaving ? p : q;
                return blendPose(hand, place(hand, WAIT[i]), ease(2 * (leaving ? t : 1 - t)));
            }
            return articulate(p, q, ease(t), side, blendPose);
        });
        return withChir(hands, chir);
    }

    /* --- timeline --- */
    play(text, { speed = 1, onItem = () => {}, onDone = () => {} } = {}) {
        const rest = this.restPose();
        const clean = text.toUpperCase().replace(/[^A-Z0-9 ]/g, '');
        const items = []; let prev = null;
        [...clean].forEach((ch, i) => {
            if (ch === ' ') { items.push({ ch, pose: rest, trans: 0.6, hold: 0.3, idx: i }); prev = null; return; }
            const original = this.poseFor(ch);
            const target = this.motionPose(original, ch);
            if (prev === ch) {        // repeated letter: relax slightly toward rest so the repeat is visible
                // Repeat with a small coordinated dip, maintaining fingertip contact.
                const lift = withChir(target.map(p => shift(p, [0, -.32, -.08])), target.chir);
                items.push({ ch: null, pose: lift, trans: 0.28, hold: 0.0, idx: i, lift: true });
            }
            const before = items.length ? items[items.length - 1].pose : this.cur;
            const changesRig = before.chir.some((c, j) => c !== target.chir[j]);
            const trans = this.smooth ? (prev === ch ? .28 : changesRig ? .84 : .55) : .55;
            items.push({ ch, pose: target, original, trans, hold: .85, idx: i });
            prev = ch;
        });
        items.push({ ch: null, pose: rest, trans: 0.8, hold: 0, idx: clean.length, end: true });
        let t = 0; items.forEach(it => { it.start = t; t += (it.trans + it.hold) / speed; it.end_t = t; });
        this.seq = { items, from: this.cur, total: t, speed, onItem, onDone, fired: -1, startTime: performance.now() / 1000 };
        this.start();
    }
    setSpeed(speed) {
        const s = this.seq;
        if (!s || !(speed > 0)) return;
        const now = s.pausedAt ?? performance.now() / 1000;
        const ratio = s.speed / speed;
        s.startTime = now - (now - s.startTime) * ratio;
        for (const item of s.items) { item.start *= ratio; item.end_t *= ratio; }
        s.total *= ratio;
        s.speed = speed;
    }

    togglePlayback() {
        const s = this.seq;
        if (!s) return false;
        const now = performance.now() / 1000;
        if (s.pausedAt == null) s.pausedAt = now;
        else { s.startTime += now - s.pausedAt; s.pausedAt = null; }
        return s.pausedAt != null;
    }

    stop(toRest = true) { this.seq = null; if (toRest && this.poses) this.apply(this.restPose()); }

    showLetter(ch) {
        this.seq = null;
        const p = this.poseFor(ch);
        this.apply(this.motionPose(p, ch), this.contactsFor(ch, p));
    }

    tick(now) {
        const s = this.seq;
        if (s && s.pausedAt == null) {
            const el = Math.max(0, now - s.startTime);
            if (el >= s.total) { const last = s.items[s.items.length - 1]; this.apply(last.pose); const d = s.onDone; this.seq = null; d(); }
            else {
                const k = s.items.findIndex(it => el < it.end_t);
                const it = s.items[k], prevPose = k === 0 ? s.from : s.items[k - 1].pose;
                const lt = (el - it.start) * s.speed, a = Math.min(1, lt / it.trans);
                const pose = a >= 1 ? it.pose : this.transition(prevPose, it.pose, a);
                const holding = a >= 1 && it.ch && it.ch !== ' ';
                if (pose !== this.cur) this.apply(pose, holding ? this.contactsFor(it.ch, it.original) : []);
                if (k !== s.fired && !it.lift) { s.fired = k; s.onItem(it, k); }
            }
        }
        this.portrait?.animate(now, !!s);
        const pulse = 0.85 + 0.25 * Math.sin(now * 6);
        this.marks.forEach(m => m.scale.setScalar(pulse));
    }

    resize() {
        const w = this.canvas.clientWidth || 640, h = this.canvas.clientHeight || 480;
        if (this.canvas.width !== Math.floor(w * this.renderer.getPixelRatio()) || this.canvas.height !== Math.floor(h * this.renderer.getPixelRatio())) {
            this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
        }
    }
    render() { this.resize(); this.controls && this.controls.update(); this.renderer.render(this.scene, this.camera); }
    start() {
        if (this.running) return;
        this.running = true;
        const loop = () => {
            this.tick(performance.now() / 1000);
            this.render();
            if (this.running) this.frame = requestAnimationFrame(loop);
        };
        this.frame = requestAnimationFrame(loop);
    }
    pause() {
        this.running = false;
        cancelAnimationFrame(this.frame);
    }
}

/* one shared off-screen avatar renders the alphabet thumbnails */
export async function makeThumbnails(letters, skin = 'medium') {
    const c = document.createElement('canvas'); c.width = c.height = 320; c.style.cssText = 'width:320px;height:320px;position:fixed;left:-9999px';
    document.body.appendChild(c);
    const av = new Avatar(c, { background: 0x1a2429, noControls: true, preserve: true });
    av.renderer.setPixelRatio(1); av.renderer.setSize(320, 320, false);
    await av.load(); av.setSkin(skin); av.camera.aspect = 1; av.setView('thumb'); av.camera.aspect = 1; av.camera.updateProjectionMatrix();
    const out = {};
    for (const L of letters) { av.showLetter(L); av.renderer.render(av.scene, av.camera); out[L] = c.toDataURL('image/jpeg', 0.85); }
    av.renderer.dispose(); c.remove();
    return out;
}
