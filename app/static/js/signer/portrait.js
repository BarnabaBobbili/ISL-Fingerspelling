/* Local MakeHuman portraits. All distances are measured in the same wrist-to-palm
 * units as the existing signing rig. Keep the measured hand poses authoritative. */
import * as THREE from 'three';
import { GLTFLoader } from '/static/vendor/loaders/GLTFLoader.js';

const V = (...args) => new THREE.Vector3(...args);
const point = o => o.getWorldPosition(V());

export const PORTRAIT_VIEWS = {
    front: { p: [0, -2.3, 15], t: [0, -2.3, 0], fov: 30.5 },
    close: { p: [0, -3.15, 10], t: [0, -3.25, 1.8], fov: 35 },
    side: { p: [8.1, -2.2, 11.8], t: [0, -2.3, .4], fov: 32 },
    above: { p: [0, 5.2, 12], t: [0, -2.7, .8], fov: 34 },
};

export function studio() {
    const c = document.createElement('canvas');
    c.width = c.height = 768;
    const ctx = c.getContext('2d');
    const light = ctx.createRadialGradient(395, 270, 4, 395, 300, 590);
    light.addColorStop(0, '#709393');
    light.addColorStop(.55, '#38565e');
    light.addColorStop(1, '#14282f');
    ctx.fillStyle = light; ctx.fillRect(0, 0, c.width, c.height);
    const map = new THREE.CanvasTexture(c);
    map.colorSpace = THREE.SRGBColorSpace;
    return map;
}

// Remove the stock fingers from the T-pose. The knitted sleeves reach the wrists.
// Rebuild only the body index so all skin weights and facial morphs stay intact.
function trimHands(mesh, cutoff) {
    const g = mesh.geometry, x = g.attributes.position;
    const triangles = g.index.array, kept = [];
    for (let i = 0; i < triangles.length; i += 3) {
        const a = triangles[i], b = triangles[i + 1], c = triangles[i + 2];
        if (Math.max(Math.abs(x.getX(a)), Math.abs(x.getX(b)), Math.abs(x.getX(c))) < cutoff)
            kept.push(a, b, c);
    }
    g.setIndex(kept);
}

class Arm {
    constructor(root, side) {
        const suffix = side < 0 ? '_r' : '_l';
        this.side = side;
        this.upper = root.getObjectByName('upperarm' + suffix);
        this.lower = root.getObjectByName('lowerarm' + suffix);
        this.wrist = root.getObjectByName('hand' + suffix);
        this.axis = V(side, 0, 0);
        this.a = this.lower.position.length() * root.scale.x;
        this.b = this.wrist.position.length() * root.scale.x;
        this.direction = V();
    }

    solve(wrist) {
        const shoulder = point(this.upper);
        const line = wrist.clone().sub(shoulder);
        const distance = line.length();
        line.normalize();
        // A slight clavicle reach is approximated by a uniform arm extension
        // at the edge of signing space. The fingertips never move off target.
        const reach = Math.max(1, distance / (this.a + this.b - .04));
        const a = this.a * reach, b = this.b * reach;
        const along = (a*a - b*b + distance*distance) / (2 * Math.max(distance, .001));
        const pole = V(this.side * .42, -1, -.32);
        pole.addScaledVector(line, -pole.dot(line)).normalize();
        const elbow = shoulder.clone().addScaledVector(line, along)
            .addScaledVector(pole, Math.sqrt(Math.max(0, a*a - along*along)));
        const upperQ = new THREE.Quaternion().setFromUnitVectors(this.axis, elbow.clone().sub(shoulder).normalize());
        const fore = this.direction.copy(wrist).sub(elbow).normalize();
        const foreQ = new THREE.Quaternion().setFromUnitVectors(this.axis.clone().applyQuaternion(upperQ), fore).multiply(upperQ);
        this.upper.quaternion.copy(this.upper.parent.getWorldQuaternion(new THREE.Quaternion()).invert()).multiply(upperQ);
        this.upper.scale.setScalar(reach);
        this.lower.quaternion.copy(upperQ.invert()).multiply(foreQ);
    }
}

export class Portrait {
    static async load(id) {
        const gltf = await new GLTFLoader().loadAsync('/static/models/' + id + '.glb');
        return new Portrait(gltf.scene, id);
    }

    constructor(root, id) {
        this.group = new THREE.Group();
        this.group.add(root);
        const fill = new THREE.DirectionalLight(0xffefe5, .94);
        fill.position.set(-5, .5, 8);
        this.group.add(fill);
        this.skin = id === 'maya' ? 0xac795e : 0xa27156;
        this.head = root.getObjectByName('head');
        this.neck = root.getObjectByName('neck_01');
        this.eyes = ['eye_l', 'eye_r'].map(name => root.getObjectByName(name));
        this.faces = [];
        const cutoff = point(root.getObjectByName('hand_l')).x - .012;
        root.traverse(o => {
            if (!o.isMesh) return;
            o.frustumCulled = false;
            o.material.envMapIntensity = .55;
            if (/^eyebrow|^eyelashes/.test(o.material.name)) {
                o.material.transparent = true;
                o.material.depthWrite = false;
                o.material.alphaTest = .04;
            } else if (o.material.alphaTest) {
                o.material.alphaToCoverage = true;
                o.material.roughness = .8;
            }
            if (o.material.name === 'body') trimHands(o, cutoff);
            if (o.material.name === 'toigo_fisherman_sweater') {
                o.receiveShadow = true;
                this.knit = o.material;
                this.knit.bumpMap = this.knit.map;
                this.knit.bumpScale = .08;
                this.knit.map = null;
                this.knit.roughness = .88;
                this.knit.envMapIntensity = .25;
            }
            if (o.morphTargetDictionary) this.faces.push(o);
        });
        if (!this.knit || !this.head || !this.neck || this.eyes.some(eye => !eye))
            throw new Error('Incomplete portrait rig');
        root.scale.setScalar(id === 'maya' ? 11.7 : 10.8);
        const shoulder = point(root.getObjectByName('upperarm_l'));
        root.position.set(0, -2.35 - shoulder.y, -1.06 - shoulder.z);
        this.arms = [-1, 1].map(side => new Arm(root, side));
        this.look = new THREE.Vector2();
        this.target = new THREE.Vector2();
        this.last = 0;
        this.reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }

    pose(hands) {
        this.arms.forEach((arm, i) => {
            const w = V().fromArray(hands[i]);
            const down = THREE.MathUtils.smoothstep(-w.y, 6.1, 7.8);
            w.lerp(V(arm.side * 2.25, -7.7, -.38), down);
            arm.solve(w);
        });
    }

    animate(t, spelling) {
        const dt = Math.min(.1, t - this.last);
        this.last = t;
        const idle = this.reduced ? 0 : 1;
        this.look.lerp(this.target, 1 - Math.exp(-dt * 5));
        const x = this.look.x * idle, y = this.look.y * idle;
        this.head.rotation.set(.018 * Math.sin(t * 1.7) * idle - y * .06, x * .105, .012 * Math.sin(t * .9) * idle);
        this.neck.rotation.y = .018 * Math.sin(t * .71) * idle;
        for (const eye of this.eyes) eye.rotation.set(-y * .045, x * .06, 0);
        // A quiet smile and a short eyelid closure, with alternating blink intervals.
        const blink = idle * Math.max(0, 1 - Math.min(Math.abs(t % 8.7 - 2.4), Math.abs(t % 8.7 - 6.1)) / .105);
        for (const mesh of this.faces) {
            for (const side of ['Left', 'Right']) {
                const dict = mesh.morphTargetDictionary, weights = mesh.morphTargetInfluences;
                if ('eyeBlink' + side in dict) weights[dict['eyeBlink' + side]] = blink;
                if ('mouthSmile' + side in dict) weights[dict['mouthSmile' + side]] = .48 + .045 * Math.sin(t * 1.2) * idle;
                if ('browOuterUp' + side in dict) weights[dict['browOuterUp' + side]] = spelling ? .08 : .02;
            }
        }
    }
}
