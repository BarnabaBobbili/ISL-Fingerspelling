// Node 22.15+  |  node tests/avatar_motion.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';

const url = path => new URL('../app' + path, import.meta.url);
registerHooks({
    resolve(specifier, context, next) {
        if (specifier === 'three') specifier = '/static/vendor/three.module.min.js';
        if (specifier.startsWith('/static/')) return { url: url(specifier).href, shortCircuit: true };
        return next(specifier, context);
    }
});
const { Avatar } = await import('/static/js/avatar.js');
const load = name => JSON.parse(readFileSync(url('/static/data/' + name + '.json'), 'utf8'));
const av = Object.create(Avatar.prototype);
av.poses = { ...load('poses').letters, ...load('digits') };
av.smooth = av.useTouched = true;
const poses = [av.restPose()];
for (const c of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789') {
    const original = av.poseFor(c);
    const pose = av.motionPose(original, c);
    for (const hand of original.slice(0, av.info(c).hands)) assert.ok(pose.includes(hand));
    poses.push(pose);
}
const length = (p, j) => {
    const parent = j % 4 === 1 ? 0 : j - 1;
    return Math.hypot(...[0, 1, 2].map(i => p[j*3+i] - p[parent*3+i]));
};
for (const a of poses) for (const b of poses) for (const t of [0, .25, .5, .75, 1]) {
    const mid = av.transition(a, b, t);
    for (const i of [0, 1]) {
        assert.ok(mid[i].every(Number.isFinite));
        for (let j = 1; j < 21; j++) {
            const x = length(mid[i], j), y = length(a[i], j), z = length(b[i], j);
            assert.ok(x >= Math.min(y, z) - 1e-5 && x <= Math.max(y, z) + 1e-5);
        }
    }
}
av.cur = poses[0];
av.start = () => {};
av.play('A22');
assert.equal(av.seq.items.filter(i => i.lift).length, 1);
const duration = av.seq.total;
av.togglePlayback();
const before = av.seq.pausedAt - av.seq.startTime;
av.setSpeed(2);
assert.ok(Math.abs((av.seq.pausedAt - av.seq.startTime) * 2 - before) < 1e-6);
assert.equal(av.seq.total, duration / 2);
console.log('Avatar transitions, held poses, repeats and timing passed');

// Load the actual rigs in Node. Skip image decoding, which needs browser APIs.
const { GLTFLoader } = await import('/static/vendor/loaders/GLTFLoader.js');
const { HandRig } = await import('/static/js/signer/rig.js');
const { Portrait } = await import('/static/js/signer/portrait.js');
const THREE = await import('three');
globalThis.window = { matchMedia: () => ({ matches: false }) };
async function model(name) {
    const bytes = readFileSync(url('/static/models/' + name + '.glb'));
    const loader = new GLTFLoader();
    loader.register(parser => ({
        name: 'test-no-images',
        loadTexture: () => Promise.resolve(new THREE.Texture()),
    }));
    return (await loader.parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), '')).scene;
}
const rigs = {};
for (const side of ['left', 'right']) {
    const rig = new HandRig(await model('hand-' + side));
    rigs[rig.handed] = rig;
    rig.original = rig.mesh.geometry.attributes.position.array.slice();
}
const tips = ['thumb', 'index-finger', 'middle-finger', 'ring-finger', 'pinky-finger'];
for (const id of ['maya', 'arun']) {
    const portrait = new Portrait(await model(id), id);
    for (const pose of poses) {
        portrait.pose(pose);
        portrait.animate(2.4, true);
        for (const [i, hand] of pose.entries()) {
            const arm = portrait.arms[i];
            const wrist = arm.wrist.getWorldPosition(new THREE.Vector3());
            assert.ok(wrist.toArray().every(Number.isFinite));
            if (hand[1] < -6.1) continue;
            assert.ok(wrist.distanceTo(new THREE.Vector3().fromArray(hand)) < 1e-5);
            const rig = rigs[pose.chir[i]];
            rig.pose(hand, arm.direction);
            assert.ok(rig.mesh.geometry.attributes.position.array.every(Number.isFinite));
            tips.forEach((name, j) => {
                const tip = rig.bones[name + '-tip'].getWorldPosition(new THREE.Vector3());
                assert.ok(tip.distanceTo(new THREE.Vector3().fromArray(hand, 12 * (j + 1))) < 1e-5);
            });
            rig.pose(hand);
            assert.deepEqual(rig.mesh.geometry.attributes.position.array, rig.original);
        }
    }
    console.log(id + ' passed wrist, fingertip and hands-only checks across 36 signs');
}
