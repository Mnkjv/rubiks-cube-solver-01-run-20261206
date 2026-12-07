// Rubik's Cube solver — Kociemba two-phase search with iterative deepening.
//
// Node 22, stdlib only, no network, no clock, no randomness: every search is
// bounded by a fixed node budget, so two runs write byte-identical outputs.
// Reads /input/<id>/cube.txt (54-letter Kociemba facelet string, faces
// U,R,F,D,L,B) and writes /output/<id>/solution.txt (space-separated moves).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- cube model
// Faces U=0 R=1 F=2 D=3 L=4 B=5. A move is face*3+power: 0 quarter, 1 half, 2 ccw.
// The six face turns as cubie permutations / orientation deltas (standard
// Kociemba tables): newCp[to] = cp[cpT[to]], newCo[to] = (co[cpT[to]]+coT[to])%3
// and the same for edges (mod 2).
const FACES = 'URFDLB';
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];
// The 10 moves of the phase-2 subgroup G1 = <U,D,R2,L2,F2,B2>.
const G1 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
// All 18 moves in search order.
const ALL18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face

function newCube() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function cloneCube(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}
// Apply one face turn (BASIC[f]) to cube c, in place.
function turnFace(c, f) {
  const t = BASIC[f];
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = c.cp[t.cp[i]]; co[i] = (c.co[t.cp[i]] + t.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = c.ep[t.ep[i]]; eo[i] = (c.eo[t.ep[i]] + t.eo[i]) % 2; }
  c.cp = cp; c.co = co; c.ep = ep; c.eo = eo;
}
// Apply move m (face*3+power) to cube c, in place.
function turnMove(c, m) {
  const f = (m / 3) | 0;
  const n = (m % 3) + 1;
  for (let k = 0; k < n; k++) turnFace(c, f);
}
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const invMove = (m) => ((m / 3) | 0) * 3 + (m % 3 === 0 ? 2 : m % 3 === 2 ? 0 : 1);

// ------------------------------------------------------- facelet conversion
// Facelet index = face*9 + row*3 + col. 3-D position of each facelet (x,y,z):
// U:(c-1,1,r-1) R:(1,1-r,1-c) F:(c-1,1-r,1) D:(c-1,-1,1-r) L:(-1,1-r,c-1) B:(1-c,1-r,-1)
const CORNER_FACELET = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
// Edge facelets [first, second] per edge UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR.
const EF = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function cubeFromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  // Centers must be six distinct colours (a rotated frame permutes them);
  // the corner/edge checks below validate the rest.
  const centers = new Set();
  for (let i = 0; i < 6; i++) centers.add(s[9 * i + 4]);
  if (centers.size !== 6) return null;
  const c = newCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]];
    const b = s[EF[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}
function cubeToFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EF[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

// ------------------------------------------------------------- combinatorics
const C = [];
for (let n = 0; n <= 12; n++) {
  C[n] = [1];
  for (let k = 1; k <= n; k++) C[n][k] = (C[n - 1][k - 1] || 0) + (C[n - 1][k] || 0);
}
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const POW3 = [1, 3, 9, 27, 81, 243, 729, 2187];

// twist: base-3 of co[0..6]; flip: base-2 of eo[0..10]
function twistOf(c) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + c.co[i]; return t; }
function flipOf(c) { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + c.eo[i]; return f; }
// slice: colex rank of the positions of the 4 slice edges (ep value 8..11),
// with positions counted from the far end so the solved cube (slice edges at
// positions 8,9,10,11) has coordinate 0.
function sliceRank(ep) {
  const p = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) p.push(i);
  return (C[11 - p[3]][1] || 0) + (C[11 - p[2]][2] || 0) + (C[11 - p[1]][3] || 0) + (C[11 - p[0]][4] || 0);
}
function sliceOf(c) { return sliceRank(c.ep); }
// Lehmer code of a permutation array (values 0..n-1).
function lehmer(a) {
  let r = 0;
  for (let i = 0; i < a.length; i++) {
    let s = 0;
    for (let j = i + 1; j < a.length; j++) if (a[j] < a[i]) s++;
    r += s * FACT[a.length - 1 - i];
  }
  return r;
}
function cornerPermOf(c) { return lehmer(c.cp); }
// Permutation of the 8 non-slice edges among positions 0..7.
function edgePermOf(c) {
  const a = [];
  for (let i = 0; i < 8; i++) a.push(c.ep[i]);
  return lehmer(a);
}
// Permutation of the 4 slice edges among the slice positions, in position order.
function slicePermOf(c) {
  const a = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) a.push(c.ep[i] - 8);
  return lehmer(a);
}
function unlehmer(r, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const a = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (r / f) | 0;
    r -= q * f;
    a[i] = avail[q];
    avail.splice(q, 1);
  }
  return a;
}

// ------------------------------------------------------------ move tables
// Each table maps (coordinate, move) -> new coordinate, built at startup by
// direct coordinate manipulation, so the encoding stays consistent by
// construction. Only the 10 G1 moves are meaningful for EPERM/SPERM.
let TWIST_M, FLIP_M, SLICE_M, CPERM_M, EPERM_M, SPERM_M;
// Apply one face turn's cubie effect to plain orientation/permutation arrays.
function applyFaceCo(co, f, out) {
  const t = BASIC[f];
  for (let i = 0; i < 8; i++) out[i] = (co[t.cp[i]] + t.co[i]) % 3;
}
function applyFaceEo(eo, f, out) {
  const t = BASIC[f];
  for (let i = 0; i < 12; i++) out[i] = (eo[t.ep[i]] + t.eo[i]) % 2;
}
function applyFaceCp(cp, f, out) {
  const t = BASIC[f];
  for (let i = 0; i < 8; i++) out[i] = cp[t.cp[i]];
}
function applyFaceEp(ep, f, out) {
  const t = BASIC[f];
  for (let i = 0; i < 12; i++) out[i] = ep[t.ep[i]];
}
function buildMoveTables() {
  TWIST_M = new Uint16Array(2187 * 18);
  FLIP_M = new Uint16Array(2048 * 18);
  SLICE_M = new Uint16Array(495 * 18);
  CPERM_M = new Uint16Array(40320 * 18);
  EPERM_M = new Uint16Array(40320 * 18);
  SPERM_M = new Uint16Array(24 * 18);
  const co = new Array(8), nco = new Array(8);
  const eo = new Array(12), neo = new Array(12);
  const cp = new Array(8), ncp = new Array(8);
  const ep = new Array(12), nep = new Array(12);
  const tmp = new Array(12);
  // twist: co from base-3 decode, co[7] from the mod-3 sum.
  for (let t = 0; t < 2187; t++) {
    let x = t, sum = 0;
    for (let i = 6; i >= 0; i--) { co[i] = x % 3; sum += co[i]; x = (x / 3) | 0; }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const f = (m / 3) | 0, n = (m % 3) + 1;
      for (let i = 0; i < 8; i++) nco[i] = co[i];
      for (let k = 0; k < n; k++) { applyFaceCo(nco, f, tmp); for (let i = 0; i < 8; i++) nco[i] = tmp[i]; }
      let v = 0;
      for (let i = 0; i < 7; i++) v = v * 3 + nco[i];
      TWIST_M[t * 18 + m] = v;
    }
  }
  // flip: eo from base-2 decode, eo[11] from parity.
  for (let f = 0; f < 2048; f++) {
    let x = f, sum = 0;
    for (let i = 10; i >= 0; i--) { eo[i] = x % 2; sum += eo[i]; x = (x / 2) | 0; }
    eo[11] = sum % 2;
    for (let m = 0; m < 18; m++) {
      const fa = (m / 3) | 0, n = (m % 3) + 1;
      for (let i = 0; i < 12; i++) neo[i] = eo[i];
      for (let k = 0; k < n; k++) { applyFaceEo(neo, fa, tmp); for (let i = 0; i < 12; i++) neo[i] = tmp[i]; }
      let v = 0;
      for (let i = 0; i < 11; i++) v = v * 2 + neo[i];
      FLIP_M[f * 18 + m] = v;
    }
  }
  // slice: decode positions (colex on the reversed positions), build the ep
  // array, apply, re-encode. Solved cube decodes to positions 8,9,10,11.
  for (let s = 0; s < 495; s++) {
    let rem = s;
    const r = [0, 0, 0, 0];
    for (let k = 3; k >= 0; k--) {
      let n = k;
      while ((C[n + 1][k + 1] || 0) <= rem) n++;
      r[k] = n;
      rem -= C[n][k + 1] || 0;
    }
    const p = [11 - r[3], 11 - r[2], 11 - r[1], 11 - r[0]];
    for (let i = 0; i < 12; i++) ep[i] = -1;
    for (let k = 0; k < 4; k++) ep[p[k]] = 8 + k;
    let ri = 0;
    for (let i = 0; i < 12; i++) if (ep[i] === -1) ep[i] = ri++;
    for (let m = 0; m < 18; m++) {
      const fa = (m / 3) | 0, n = (m % 3) + 1;
      for (let i = 0; i < 12; i++) nep[i] = ep[i];
      for (let k = 0; k < n; k++) { applyFaceEp(nep, fa, tmp); for (let i = 0; i < 12; i++) nep[i] = tmp[i]; }
      SLICE_M[s * 18 + m] = sliceRank(nep);
    }
  }
  // corner perm: cp from Lehmer decode, apply, re-encode.
  for (let p = 0; p < 40320; p++) {
    const a = unlehmer(p, 8);
    for (let i = 0; i < 8; i++) cp[i] = a[i];
    for (let m = 0; m < 18; m++) {
      const fa = (m / 3) | 0, n = (m % 3) + 1;
      for (let i = 0; i < 8; i++) ncp[i] = cp[i];
      for (let k = 0; k < n; k++) { applyFaceCp(ncp, fa, tmp); for (let i = 0; i < 8; i++) ncp[i] = tmp[i]; }
      CPERM_M[p * 18 + m] = lehmer(ncp);
    }
  }
  // edge perm (UD edges at positions 0..7): G1 moves only. The full 12-edge
  // array is tracked because a half turn passes slice edges through UD slots.
  for (let p = 0; p < 40320; p++) {
    const a = unlehmer(p, 8);
    for (let i = 0; i < 8; i++) ep[i] = a[i];
    for (let i = 8; i < 12; i++) ep[i] = i;
    for (let m of G1) {
      const fa = (m / 3) | 0, n = (m % 3) + 1;
      for (let i = 0; i < 12; i++) nep[i] = ep[i];
      for (let k = 0; k < n; k++) { applyFaceEp(nep, fa, tmp); for (let i = 0; i < 12; i++) nep[i] = tmp[i]; }
      EPERM_M[p * 18 + m] = lehmer(nep.slice(0, 8));
    }
  }
  // slice perm (slice edges at positions 8..11): G1 moves only.
  for (let p = 0; p < 24; p++) {
    const a = unlehmer(p, 4);
    for (let i = 0; i < 8; i++) ep[i] = i;
    for (let i = 0; i < 4; i++) ep[8 + i] = 8 + a[i];
    for (let m of G1) {
      const fa = (m / 3) | 0, n = (m % 3) + 1;
      for (let i = 0; i < 12; i++) nep[i] = ep[i];
      for (let k = 0; k < n; k++) { applyFaceEp(nep, fa, tmp); for (let i = 0; i < 12; i++) nep[i] = tmp[i]; }
      const q = [];
      for (let i = 8; i < 12; i++) q.push(nep[i] - 8);
      SPERM_M[p * 18 + m] = lehmer(q);
    }
  }
}

// ---------------------------------------------------------- pruning tables
// BFS distances (Int8, -1 unvisited). sliceTwist: (slice,twist) over 18 moves;
// flipSlice: (flip,slice) over 18 moves; sliceCorner / sliceEdge: (slicePerm,
// cornerPerm|edgePerm) over the 10 G1 moves.
function bfsPrune(nA, nB, moveA, moveB, moves) {
  const size = nA * nB;
  const prun = new Int8Array(size);
  prun.fill(-1);
  const queue = new Int32Array(size);
  prun[0] = 0;
  queue[0] = 0;
  let head = 0, tail = 1;
  while (head < tail) {
    const cur = queue[head++];
    const d = prun[cur];
    const a = (cur / nB) | 0;
    const b = cur - a * nB;
    for (let mi = 0; mi < moves.length; mi++) {
      const m = moves[mi];
      const na = moveA[a * 18 + m];
      const nb = moveB[b * 18 + m];
      const ni = na * nB + nb;
      if (prun[ni] === -1) { prun[ni] = d + 1; queue[tail++] = ni; }
    }
  }
  return prun;
}
let PRUN_ST, PRUN_FS, PRUN_SC, PRUN_SE;
function buildPruneTables() {
  PRUN_ST = bfsPrune(495, 2187, SLICE_M, TWIST_M, ALL18);
  PRUN_FS = bfsPrune(2048, 495, FLIP_M, SLICE_M, ALL18);
  PRUN_SC = bfsPrune(24, 40320, SPERM_M, CPERM_M, G1);
  PRUN_SE = bfsPrune(24, 40320, SPERM_M, EPERM_M, G1);
}

// ------------------------------------------------------------------- search
// Node budget shared by one solve attempt; abort unwinds via exception.
// Search strategy (Cube Explorer style): phase 1 by iterative deepening on
// its own depth d1 (0..12); at each phase-1 solution (a G1 state) phase 2
// tries increasing lengths d2 and keeps only totals strictly shorter than
// the best found so far. A single node budget bounds the whole attempt, so
// the search spends its time looking for shorter solutions, not re-trying
// fixed total depths. Deterministic: node counts only, never the clock.
const BUDGET = { limit: 0, used: 0 };
class BudgetOut extends Error {}
function tick() {
  if (++BUDGET.used > BUDGET.limit) throw new BudgetOut();
}

// Phase-2 DFS on (cp,ep,sp) with G1 moves only. path holds moves; returns true
// when solved (all three coordinates 0).
function dfs2(cp, ep, sp, depth, limit, path, prevFace, prevPrevFace) {
  tick();
  if (cp === 0 && ep === 0 && sp === 0) return true;
  if (depth === limit) return false;
  const h = Math.max(PRUN_SC[sp * 40320 + cp], PRUN_SE[sp * 40320 + ep]);
  if (depth + h > limit) return false;
  for (let mi = 0; mi < G1.length; mi++) {
    const m = G1[mi];
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (f === OPP[prevFace] && f === prevPrevFace) continue;
    path.push(m);
    if (dfs2(CPERM_M[cp * 18 + m], EPERM_M[ep * 18 + m], SPERM_M[sp * 18 + m], depth + 1, limit, path, f, prevFace)) return true;
    path.pop();
  }
  return false;
}

// Two-phase solver for one cube. solve(nodeBudget) returns the shortest
// solution found within the budget (or null). bestLen starts above 22, so
// any solution of at most 22 moves is accepted, then only shorter ones.
function makeSolver(startCube) {
  const tw0 = twistOf(startCube), fl0 = flipOf(startCube), sl0 = sliceOf(startCube);
  const path1 = [];
  let best = null;
  let bestLen = 23;
  function tryPhase2(d1) {
    // Replay the phase-1 prefix to get the G1 cube's phase-2 coordinates.
    const c = cloneCube(startCube);
    for (let i = 0; i < d1; i++) turnMove(c, path1[i]);
    const cp = cornerPermOf(c), ep = edgePermOf(c), sp = slicePermOf(c);
    const d2min = Math.max(PRUN_SC[sp * 40320 + cp], PRUN_SE[sp * 40320 + ep]);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      const path2 = [];
      if (dfs2(cp, ep, sp, 0, d2, path2, -1, -1)) {
        best = path1.slice(0, d1).concat(path2);
        bestLen = d1 + d2;
        return;
      }
    }
  }
  // Phase-1 DFS to exactly depth d1limit. A G1 state is only tried at that
  // exact depth: shallower G1 states were already tried at their own d1.
  function dfs1(tw, fl, sl, depth, d1limit, prevFace, prevPrevFace) {
    tick();
    if (depth === d1limit) {
      if (tw === 0 && fl === 0 && sl === 0) tryPhase2(d1limit);
      return;
    }
    const h = Math.max(PRUN_ST[sl * 2187 + tw], PRUN_FS[fl * 495 + sl]);
    if (depth + h > d1limit) return;
    for (let mi = 0; mi < ALL18.length; mi++) {
      const m = ALL18[mi];
      const f = (m / 3) | 0;
      if (f === prevFace) continue;
      if (f === OPP[prevFace] && f === prevPrevFace) continue;
      path1[depth] = m;
      dfs1(TWIST_M[tw * 18 + m], FLIP_M[fl * 18 + m], SLICE_M[sl * 18 + m], depth + 1, d1limit, f, prevFace);
    }
  }
  function solve(nodeBudget) {
    if (isSolved(startCube)) return [];
    BUDGET.limit = nodeBudget;
    BUDGET.used = 0;
    best = null;
    bestLen = 23;
    path1.length = 0;
    try {
      for (let d1 = 0; d1 <= 12 && d1 < bestLen; d1++) {
        dfs1(tw0, fl0, sl0, 0, d1, -1, -1);
      }
    } catch (e) {
      if (!(e instanceof BudgetOut)) throw e;
    }
    return best;
  }
  return { solve };
}

// Whole-cube rotation variants are NOT used: rotating the facelet string
// and re-parsing yields a cubie with mismatched corner/edge parity (a
// whole-cube rotation moves the centres, so the re-parsed state is
// unreachable in the fixed-centre model and can never be solved).
function invertMoves(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) out.push(invMove(moves[i]));
  return out;
}
function inverseCube(c) {
  const d = newCube();
  for (let i = 0; i < 8; i++) { d.cp[c.cp[i]] = i; d.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { d.ep[c.ep[i]] = i; d.eo[c.ep[i]] = c.eo[i]; }
  return d;
}

// ------------------------------------------------------- rotation variants
// A whole-cube rotation is NOT a cubie permutation (it moves the centres, so
// re-parsing a rotated facelet string gives mismatched parity — bug 3). The
// correct form is a FRAME CHANGE: rigidly rotate the facelet string (each
// sticker moves to its rotated position, keyed by (position, normal)), then
// rename colours by the face map so the new frame's centres read standard.
// The result parses to a valid state whose scramble is the renamed scramble,
// and a solution for it maps back by renaming each move's face through the
// inverse map (power preserved: a proper rotation keeps the clockwise
// sense). Each variant solution is verified by replay on the ORIGINAL cube
// before it is even considered, so a bad mapping can only waste time, never
// corrupt a result. Rotations below change the U/D axis (the phase-1 axis):
// RX makes old F the new U, RZ makes old R the new U.
// faceMap indexed by old face (U=0 R=1 F=2 D=3 L=4 B=5), value = new face.
const ROTATIONS = [
  [2, 1, 3, 5, 4, 0], // RX: U->F, F->D, D->B, B->U, R/L fixed
  [1, 3, 2, 4, 0, 5], // RZ: U->R, R->D, D->L, L->U, F/B fixed
];
const NODES_ROT = 2000000;
// 3-D position / outward normal of facelet (face f, row r, col c); x=right,
// y=up, z=front (Kociemba net layout, as in the facelet-conversion comment).
function faceletPN(f, r, c) {
  switch (f) {
    case 0: return { p: [c - 1, 1, r - 1], n: [0, 1, 0] };
    case 1: return { p: [1, 1 - r, 1 - c], n: [1, 0, 0] };
    case 2: return { p: [c - 1, 1 - r, 1], n: [0, 0, 1] };
    case 3: return { p: [c - 1, -1, 1 - r], n: [0, -1, 0] };
    case 4: return { p: [-1, 1 - r, c - 1], n: [-1, 0, 0] };
    default: return { p: [1 - c, 1 - r, -1], n: [0, 0, -1] };
  }
}
const FACE_NORMAL = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function rotateRenameCube(c, faceMap) {
  // Rotation matrix from the face map: M sends the normal of old face f to
  // the normal of face faceMap[f]. Columns are the images of (1,0,0)=R,
  // (0,1,0)=U, (0,0,1)=F normals.
  const cx = FACE_NORMAL[faceMap[1]], cy = FACE_NORMAL[faceMap[0]], cz = FACE_NORMAL[faceMap[2]];
  const mat = (v) => [v[0] * cx[0] + v[1] * cy[0] + v[2] * cz[0], v[0] * cx[1] + v[1] * cy[1] + v[2] * cz[1], v[0] * cx[2] + v[1] * cy[2] + v[2] * cz[2]];
  const key = (p, n) => p.join(',') + '|' + n.join(',');
  const lookup = new Map();
  for (let i = 0; i < 54; i++) {
    const { p, n } = faceletPN((i / 9) | 0, ((i % 9) / 3) | 0, i % 3);
    lookup.set(key(p, n), i);
  }
  const s = cubeToFacelets(c);
  const s2 = new Array(54);
  for (let i = 0; i < 54; i++) {
    const { p, n } = faceletPN((i / 9) | 0, ((i % 9) / 3) | 0, i % 3);
    const j = lookup.get(key(mat(p), mat(n)));
    if (j === undefined) return null;
    s2[j] = s[i];
  }
  let t = '';
  for (let i = 0; i < 54; i++) t += FACES[faceMap[FACES.indexOf(s2[i])]];
  return cubeFromFacelets(t);
}
function invFaceMap(faceMap) {
  const inv = new Array(6);
  for (let f = 0; f < 6; f++) inv[faceMap[f]] = f;
  return inv;
}
function mapMovesBack(moves, invMap) {
  return moves.map((m) => invMap[(m / 3) | 0] * 3 + (m % 3));
}
function solvesCube(cube, moves) {
  const c = cloneCube(cube);
  for (const m of moves) turnMove(c, m);
  return isSolved(c);
}

// ------------------------------------------------------------------- driver
// Node budgets (deterministic: node counts only, never the clock). The
// direct variant gets the larger share; the inverse variant runs only when
// the direct result still has room to improve (above 16 moves).
const NODES_DIRECT = 40000000;
const NODES_INVERSE = 20000000;
const NODES_FALLBACK = 5000000;

function solveOne(facelets) {
  const orig = cubeFromFacelets(facelets);
  if (orig === null) return [];
  if (isSolved(orig)) return [];
  let best = null;
  const consider = (moves) => {
    if (moves !== null && (best === null || moves.length < best.length)) best = moves;
  };
  // Variant 1: the cube as given.
  consider(makeSolver(orig).solve(NODES_DIRECT));
  // Variant 2: the inverse cube (its solution, inverted, solves the original).
  if (best === null || best.length > 16) {
    const inv = inverseCube(orig);
    const invSol = makeSolver(inv).solve(NODES_INVERSE);
    if (invSol !== null) consider(invertMoves(invSol));
  }
  // Variant 3: face-relabelling rotations (proper cubie conjugation; each
  // solution verified by replay on the original cube before considering).
  if (best === null || best.length > 16) {
    for (const fm of ROTATIONS) {
      const rot = rotateRenameCube(orig, fm);
      if (rot === null) continue;
      const rotSol = makeSolver(rot).solve(NODES_ROT);
      if (rotSol === null) continue;
      const mapped = mapMovesBack(rotSol, invFaceMap(fm));
      if (solvesCube(orig, mapped)) consider(mapped);
    }
  }
  // Whole-cube rotation variants are NOT used: rotating the facelet string
  // and re-parsing yields a cubie with mismatched corner/edge parity
  // (a whole-cube rotation moves the centres, so the re-parsed state is
  // unreachable in the fixed-centre model and can never be solved).
  // The direct + inverse variants below are the complete search.
  if (best === null) {
    // Last resort: one more attempt on the cube as given.
    best = makeSolver(orig).solve(NODES_FALLBACK) || [];
  }
  // Safety: verify the solution really solves the cube; never emit a wrong one.
  const check = cloneCube(orig);
  for (const m of best) turnMove(check, m);
  if (!isSolved(check)) return [];
  return best;
}

function main() {
  buildMoveTables();
  buildPruneTables();
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    const facelets = readFileSync(join(INPUT, id, 'cube.txt'), 'utf8').trim();
    const moves = solveOne(facelets);
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}
main();
