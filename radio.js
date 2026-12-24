// A small ray model of a room: the direct path and up to two reflections (image method).
// Units: metres, except antenna positions, which are in wavelengths.
const ROOM = { depth: 9, width: 7, height: 3 };
const STATION = { x: 0, y: ROOM.width / 2, z: 2.2 };
const PHONE_HEIGHT = 1.2;
const WAVELENGTH = 299792458 / 28e9;
const RANGE_BIN = 299792458 / (128 * 240e3);
const BOUNCE = 0.35;        // amplitude kept at each reflection, about -9 dB
const PILLAR = 0.35;        // radius
const BLOCKED = 0.05;       // amplitude kept behind the pillar, about -26 dB

function crossesPillar(ax, ay, bx, by, pillar) {
  // The straight line to an image crosses mirrored rooms, so test the mirrored pillars too.
  for (const px of [pillar.x, 2 * ROOM.depth - pillar.x])
    for (const py of [pillar.y, -pillar.y, 2 * ROOM.width - pillar.y]) {
      const dx = bx - ax, dy = by - ay;
      const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)));
      if (Math.hypot(ax + t * dx - px, ay + t * dy - py) < PILLAR) return true;
    }
  return false;
}

function tracePaths(phone, pillar) {
  const paths = [];
  for (const back of [0, 1]) for (const side of [0, -1, 1]) for (const level of [0, -1, 1]) {
    const bounces = back + Math.abs(side) + Math.abs(level);
    if (bounces > 2) continue;
    const x = back ? 2 * ROOM.depth - phone.x : phone.x;
    const y = side < 0 ? -phone.y : side > 0 ? 2 * ROOM.width - phone.y : phone.y;
    const z = level < 0 ? -PHONE_HEIGHT : level > 0 ? 2 * ROOM.height - PHONE_HEIGHT : PHONE_HEIGHT;
    const d = [x - STATION.x, y - STATION.y, z - STATION.z], length = Math.hypot(...d);
    const blocked = pillar && crossesPillar(STATION.x, STATION.y, x, y, pillar);
    paths.push({
      back, side, level, bounces, length, blocked, x, y,
      amplitude: BOUNCE ** bounces / length * (blocked ? BLOCKED : 1),
      // The array faces into the room: its x axis is the width, its y axis the height.
      direction: [d[1] / length, d[2] / length, d[0] / length],
    });
  }
  return paths;
}

// Route of a path on the floor plan, folded back into the room.
function floorPlan(path, phone) {
  const points = [[STATION.x, STATION.y]], cuts = [];
  const dx = path.x - STATION.x, dy = path.y - STATION.y;
  if (path.back) cuts.push((ROOM.depth - STATION.x) / dx);
  if (path.side) cuts.push(((path.side < 0 ? 0 : ROOM.width) - STATION.y) / dy);
  for (const t of cuts.sort((a, b) => a - b)) {
    let x = STATION.x + t * dx, y = STATION.y + t * dy;
    if (x > ROOM.depth) x = 2 * ROOM.depth - x;
    if (y < 0) y = -y; else if (y > ROOM.width) y = 2 * ROOM.width - y;
    points.push([x, y]);
  }
  points.push([phone.x, phone.y]);
  return points;
}

// Beams as separate real and imaginary parts, [beams x antennas].
function pointingBeams(array, directions) {
  const n = array.length, re = new Float32Array(directions.length * n), im = new Float32Array(directions.length * n);
  directions.forEach((d, k) => array.forEach((p, a) => {
    const phase = -2 * Math.PI * (d[0] * p[0] + d[1] * p[1] + d[2] * p[2]);
    re[k * n + a] = Math.cos(phase) / Math.sqrt(n);
    im[k * n + a] = Math.sin(phase) / Math.sqrt(n);
  }));
  return { re, im, count: directions.length, antennas: n };
}

function weightedBeams(phase, gain) {
  const n = phase[0].length, re = new Float32Array(phase.length * n), im = new Float32Array(phase.length * n);
  phase.forEach((row, k) => row.forEach((value, a) => {
    re[k * n + a] = gain[k][a] * Math.cos(value);
    im[k * n + a] = gain[k][a] * Math.sin(value);
  }));
  return { re, im, count: phase.length, antennas: n };
}

const vector = (theta, phi) => {
  const t = theta * Math.PI / 180, p = phi * Math.PI / 180;
  return [Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)];
};

// `count` directions spread evenly over the half space in front of the array.
const evenDirections = count => Array.from({ length: count }, (_, i) =>
  vector(Math.asin(Math.sqrt((i + 0.5) / count)) * 180 / Math.PI, (i * 222.4922) % 360));

// Power received with each beam, averaged over 128 subcarriers.
function measure(beams, array, paths) {
  const P = paths.length, n = beams.antennas;
  const sr = paths.map(({ direction: d }) => Float32Array.from(array, p => Math.cos(2 * Math.PI * (d[0] * p[0] + d[1] * p[1] + d[2] * p[2]))));
  const si = paths.map(({ direction: d }) => Float32Array.from(array, p => Math.sin(2 * Math.PI * (d[0] * p[0] + d[1] * p[1] + d[2] * p[2]))));
  const cr = new Float64Array(P * P), ci = new Float64Array(P * P);
  for (let p = 0; p < P; p++) for (let q = 0; q < P; q++) {
    const gap = paths[p].length - paths[q].length, power = paths[p].amplitude * paths[q].amplitude;
    for (let f = 0; f < 128; f++) {
      const phase = -2 * Math.PI * (gap / WAVELENGTH + f / 128 * gap / RANGE_BIN);
      cr[p * P + q] += power * Math.cos(phase) / 128;
      ci[p * P + q] += power * Math.sin(phase) / 128;
    }
  }
  const rss = new Float64Array(beams.count), br = new Float64Array(P), bi = new Float64Array(P);
  for (let k = 0; k < beams.count; k++) {
    for (let p = 0; p < P; p++) {
      let r = 0, i = 0;
      const xr = sr[p], xi = si[p];
      for (let a = 0, o = k * n; a < n; a++, o++) {
        r += beams.re[o] * xr[a] - beams.im[o] * xi[a];
        i += beams.re[o] * xi[a] + beams.im[o] * xr[a];
      }
      br[p] = r; bi[p] = i;
    }
    let sum = 0;
    for (let p = 0; p < P; p++) for (let q = 0; q < P; q++) {
      const r = br[p] * br[q] + bi[p] * bi[q], i = bi[p] * br[q] - br[p] * bi[q];
      sum += cr[p * P + q] * r - ci[p * P + q] * i;
    }
    rss[k] = Math.max(sum, 0);
  }
  return rss;
}

if (typeof module !== "undefined") module.exports = { tracePaths, measure, pointingBeams, weightedBeams, vector, evenDirections, floorPlan, ROOM, STATION, WAVELENGTH, RANGE_BIN };
