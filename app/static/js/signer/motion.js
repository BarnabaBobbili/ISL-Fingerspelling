/* Interpolate wrist orientation separately from finger articulation. */
import * as THREE from 'three';

const point = (p, i) => new THREE.Vector3().fromArray(p, 3 * i);
function palm(p) {
    const origin = point(p, 0);
    const y = point(p, 9).sub(origin).normalize();
    const z = point(p, 5).sub(point(p, 17)).cross(y);
    if (z.lengthSq() < 1e-8) return null;
    z.normalize();
    const x = y.clone().cross(z);
    return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

function rotate(p, rotation, offset) {
    const out = new Float32Array(63);
    const origin = point(p, 0);
    for (let j = 0; j < 21; j++)
        point(p, j).sub(origin).applyQuaternion(rotation).add(offset).toArray(out, j * 3);
    return out;
}

export function articulate(from, to, t, side, blend) {
    if (t <= 0) return from;
    if (t >= 1) return to;
    const a = palm(from), b = palm(to);
    if (!a || !b) return blend(from, to, t);
    const orientation = a.clone().slerp(b, t);
    const start = point(from, 0), end = point(to, 0);
    const wrist = start.clone().lerp(end, t);
    const arc = Math.min(.22, start.distanceTo(end) * .13) * 4 * t * (1 - t);
    wrist.x += side * arc;
    wrist.y += arc * .55;
    wrist.z += side * arc * .75;
    const zero = new THREE.Vector3();
    const local = blend(rotate(from, a.invert(), zero), rotate(to, b.invert(), zero), t);
    return rotate(local, orientation, wrist);
}
