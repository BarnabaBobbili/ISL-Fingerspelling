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
