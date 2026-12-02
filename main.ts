'use strict';
// Nonogram solver: exact line DP + line solving + full probing + DFS,
// plus loopy belief propagation with decimation for the large tiers.
// Written from scratch from the competition spec (RESEARCH.md).
// Deterministic: all budgets are work counts, never wall clock; the only
// randomness comes from a seeded PRNG (mulberry32) with fixed seeds.
const fs = require('fs');
const path = require('path');

// ---------- deterministic PRNG ----------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- parsing ----------
function parseClue(s) {
  if (!s || s === '0') return [];
  return s.split(/\s+/).map(Number);
}
function parsePuzzle(text) {
  const lines = text.split('\n');
  if (lines.length && lines[lines.length - 1] === '') lines.pop();
  const parts = lines[0].trim().split(/\s+/);
  const W = Number(parts[0]), H = Number(parts[1]);
  const rowClues = [], colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue((lines[1 + r] || '0').trim()));
  for (let c = 0; c < W; c++) colClues.push(parseClue((lines[1 + H + c] || '0').trim()));
  return { W, H, rowClues, colClues };
}

// ---------- weighted exact line DP ----------
// States (j, r): j blocks completed (0..k), r = length of the currently open
// block (0 = in a gap). Block lengths B[0..k-1].
// wF[i], wE[i]: weights of filled / empty at cell i (0 = impossible).
// Returns { ok, marg } with marg[i] = P(cell i filled); a cell is forced
// filled iff marg == 1, forced empty iff marg == 0 (exact when weights are
// 0/1: zero counts stay exactly zero, so forced detection is exact).
// With exact=true the weights are all 0/1 and the DP counts placements as
// raw integers (max ~2e11, far below 2^53), so the per-row normalization is
// skipped: it only guards against underflow with fractional weights.
// With exact=false (BP weights) rows are normalized by their sum; the scale
// factors cancel in the per-cell marginal ratio.
const dpCache = new Map();
function dpScratch(n, k, maxB) {
  const key = n + '|' + k + '|' + maxB;
  let s = dpCache.get(key);
  if (!s) {
    const S = (k + 1) * (maxB + 1);
    s = {
      S,
      f: new Float64Array((n + 1) * S),
      bA: new Float64Array(S),
      bB: new Float64Array(S),
      marg: new Float64Array(n),
    };
    if (dpCache.size > 128) dpCache.clear();
    dpCache.set(key, s);
  }
  return s;
}
function lineDP(n, B, wF, wE, work, exact) {
  const k = B.length;
  let maxB = 0;
  for (let i = 0; i < k; i++) if (B[i] > maxB) maxB = B[i];
  const sc = dpScratch(n, k, maxB);
  const S = sc.S, f = sc.f, stride = maxB + 1;
  work.used++;
  if (work.used > work.cap) return { ok: false, marg: null, over: true };
  f.fill(0);
  f[0] = 1;
  for (let pos = 0; pos < n; pos++) {
    const f0 = pos * S, f1 = (pos + 1) * S;
    const wf = wF[pos], we = wE[pos];
    let any = false;
    for (let j = 0; j <= k; j++) {
      const base0 = f0 + j * stride;
      const base1 = f1 + j * stride;
      for (let r = 0; r <= maxB; r++) {
        const v = f[base0 + r];
        if (v === 0) continue;
        if (we !== 0) {
          if (r === 0) { f[base1 + 0] += v * we; any = true; }
          else if (r === B[j]) { f[f1 + (j + 1) * stride + 0] += v * we; any = true; }
        }
        if (wf !== 0 && j < k && r < B[j]) { f[base1 + r + 1] += v * wf; any = true; }
      }
    }
    if (exact) {
      if (!any) return { ok: false, marg: null };
    } else {
      let sum = 0;
      for (let i = 0; i < S; i++) sum += f[f1 + i];
      if (sum === 0) return { ok: false, marg: null };
      const inv = 1 / sum;
      for (let i = 0; i < S; i++) f[f1 + i] *= inv;
    }
  }
  // backward: bN holds b[pos+1], bC is built as b[pos]
  let bN = sc.bA, bC = sc.bB;
  bN.fill(0);
  bN[k * stride + 0] = 1;
  if (k > 0) bN[(k - 1) * stride + B[k - 1]] += 1;
  const marg = sc.marg;
  for (let pos = n - 1; pos >= 0; pos--) {
    const f0 = pos * S;
    const wf = wF[pos], we = wE[pos];
    let mf = 0, me = 0;
    for (let j = 0; j <= k; j++) {
      const fb = f0 + j * stride;
      const bb = j * stride;
      for (let r = 0; r <= maxB; r++) {
        const v = f[fb + r];
        if (v !== 0) {
          if (wf !== 0 && j < k && r < B[j]) mf += v * wf * bN[j * stride + r + 1];
          if (we !== 0) {
            if (r === 0) me += v * we * bN[j * stride + 0];
            else if (r === B[j]) me += v * we * bN[(j + 1) * stride + 0];
          }
        }
        let s = 0;
        if (we !== 0) {
          if (r === 0) s += we * bN[bb + 0];
          else if (r === B[j]) s += we * bN[(j + 1) * stride + 0];
        }
        if (wf !== 0 && j < k && r < B[j]) s += wf * bN[bb + r + 1];
        bC[bb + r] = s;
      }
    }
    const tot = mf + me;
    if (tot === 0) return { ok: false, marg: null };
    marg[pos] = mf / tot;
    if (!exact) {
      let sum = 0;
      for (let i = 0; i < S; i++) sum += bC[i];
      if (sum === 0) return { ok: false, marg: null };
      const inv = 1 / sum;
      for (let i = 0; i < S; i++) bC[i] *= inv;
    }
    const tmp = bN; bN = bC; bC = tmp;
  }
  return { ok: true, marg };
}

// ---------- line solving to a fixed point (dirty-line tracking) ----------
// g: Int8Array(W*H), -1 unknown, 0 empty, 1 filled. Modified in place.
// Returns { status: 'solved'|'stuck'|'contradiction', unknown }.
// changedOut (optional array) collects indices set during this call.
// Scratch arrays are module-level (lineSolve is never re-entrant) to avoid
// allocation churn across the tens of thousands of trial calls.
const LS = {
  wF: new Float64Array(128), wE: new Float64Array(128),
  rowDirty: new Uint8Array(128), colDirty: new Uint8Array(128),
};
function lineSolve(puz, g, work, changedOut, init) {
  const { W, H, rowClues, colClues } = puz;
  const N = W * H;
  const rowDirty = LS.rowDirty, colDirty = LS.colDirty;
  rowDirty.fill(0, 0, H);
  colDirty.fill(0, 0, W);
  if (init) {
    for (const r of init.rows) rowDirty[r] = 1;
    for (const c of init.cols) colDirty[c] = 1;
  } else {
    rowDirty.fill(1, 0, H);
    colDirty.fill(1, 0, W);
  }
  const wF = LS.wF, wE = LS.wE;
  let unknown = 0;
  for (let i = 0; i < N; i++) if (g[i] === -1) unknown++;
  let progress = true;
  while (progress) {
    progress = false;
    for (let r = 0; r < H; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      if (work.used >= work.cap) return { status: 'stuck', unknown };
      for (let c = 0; c < W; c++) {
        const v = g[r * W + c];
        wF[c] = v === 0 ? 0 : 1;
        wE[c] = v === 1 ? 0 : 1;
      }
      const res = lineDP(W, rowClues[r], wF, wE, work, true);
      if (!res.ok) return { status: 'contradiction', unknown };
      const marg = res.marg;
      for (let c = 0; c < W; c++) {
        const i = r * W + c;
        if (g[i] !== -1) continue;
        if (marg[c] === 1) {
          g[i] = 1; unknown--; progress = true; colDirty[c] = 1;
          if (changedOut) changedOut.push(i);
        } else if (marg[c] === 0) {
          g[i] = 0; unknown--; progress = true; colDirty[c] = 1;
          if (changedOut) changedOut.push(i);
        }
      }
    }
    for (let c = 0; c < W; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      if (work.used >= work.cap) return { status: 'stuck', unknown };
      for (let r = 0; r < H; r++) {
        const v = g[r * W + c];
        wF[r] = v === 0 ? 0 : 1;
        wE[r] = v === 1 ? 0 : 1;
      }
      const res = lineDP(H, colClues[c], wF, wE, work, true);
      if (!res.ok) return { status: 'contradiction', unknown };
      const marg = res.marg;
      for (let r = 0; r < H; r++) {
        const i = r * W + c;
        if (g[i] !== -1) continue;
        if (marg[r] === 1) {
          g[i] = 1; unknown--; progress = true; rowDirty[r] = 1;
          if (changedOut) changedOut.push(i);
        } else if (marg[r] === 0) {
          g[i] = 0; unknown--; progress = true; rowDirty[r] = 1;
          if (changedOut) changedOut.push(i);
        }
      }
    }
  }
  return { status: unknown === 0 ? 'solved' : 'stuck', unknown };
}

// ---------- full probing ----------
// Try every unknown cell both ways (with line solving). A value that
// contradicts is ruled out; cells both trials agree on are set. Repeats
// to a fixed point. Modifies g in place.
// Returns 'solved' | 'stuck' | 'contradiction'.
function probe(puz, g, work) {
  const { W } = puz;
  const N = g.length;
  const stamp = new Uint8Array(N);
  // Caller guarantees g is line-solve settled; trials start from a settled
  // grid + one cell, so each trial line-solve only dirties that cell's
  // row and column. After a pass sets cells, propagate from those lines.
  const { H } = puz;
  let guard = 0;
  while (guard++ < 8) {
    const unknowns = [];
    for (let i = 0; i < N; i++) if (g[i] === -1) unknowns.push(i);
    if (!unknowns.length) return 'solved';
    // Most-constrained first: cells on lines with fewest unknowns are the
    // most likely to rule out a value, so trying them first shrinks the
    // remaining trial list within this pass.
    if (unknowns.length > 1) {
      const rowU = new Uint16Array(H), colU = new Uint16Array(W);
      for (const i of unknowns) { rowU[(i / W) | 0]++; colU[i % W]++; }
      unknowns.sort((a, b) => {
        const ka = Math.min(rowU[(a / W) | 0], colU[a % W]);
        const kb = Math.min(rowU[(b / W) | 0], colU[b % W]);
        return ka - kb || a - b;
      });
    }
    let changed = false;
    const changedCells = [];
    for (const idx of unknowns) {
      if (g[idx] !== -1) continue;
      if (work.used >= work.cap) return 'stuck';
      const r0 = Math.floor(idx / W), c0 = idx % W;
      const dirty = { rows: [r0], cols: [c0] };
      const t1 = g.slice(); t1[idx] = 1;
      const ch1 = [];
      const r1 = lineSolve(puz, t1, work, ch1, dirty);
      const t2 = g.slice(); t2[idx] = 0;
      const ch2 = [];
      const r2 = lineSolve(puz, t2, work, ch2, dirty);
      if (r1.status === 'contradiction' && r2.status === 'contradiction') return 'contradiction';
      if (r1.status === 'solved') { g.set(t1); return 'solved'; }
      if (r2.status === 'solved') { g.set(t2); return 'solved'; }
      if (r1.status === 'contradiction') { g[idx] = 0; changed = true; changedCells.push(idx); continue; }
      if (r2.status === 'contradiction') { g[idx] = 1; changed = true; changedCells.push(idx); continue; }
      for (const c of ch1) stamp[c] = 1;
      for (const c of ch2) {
        if (stamp[c] === 1 && g[c] === -1 && t1[c] === t2[c]) {
          g[c] = t1[c]; changed = true; changedCells.push(c);
        }
      }
      for (const c of ch1) stamp[c] = 0;
    }
    if (!changed) return 'stuck';
    const rows = [], cols = [];
    const rSeen = new Uint8Array(puz.H), cSeen = new Uint8Array(puz.W);
    for (const i of changedCells) {
      const r = Math.floor(i / W), c = i % W;
      if (!rSeen[r]) { rSeen[r] = 1; rows.push(r); }
      if (!cSeen[c]) { cSeen[c] = 1; cols.push(c); }
    }
    const ls = lineSolve(puz, g, work, null, { rows, cols });
    if (ls.status === 'contradiction') return 'contradiction';
    if (ls.status === 'solved') return 'solved';
    if (work.used >= work.cap) return 'stuck';
  }
  return 'stuck';
}

// ---------- DFS with probing (small / medium tiers) ----------
// Branch on the first unknown cell of the line (row or column) with the
// fewest unknown cells; FILLED first. Returns a solved grid or null.
function pickBranchCell(puz, g) {
  const { W, H } = puz;
  let bestLine = -1, bestIsRow = true, bestCount = Infinity;
  for (let r = 0; r < H; r++) {
    let n = 0;
    for (let c = 0; c < W; c++) if (g[r * W + c] === -1) n++;
    if (n > 0 && n < bestCount) { bestCount = n; bestLine = r; bestIsRow = true; }
  }
  for (let c = 0; c < W; c++) {
    let n = 0;
    for (let r = 0; r < H; r++) if (g[r * W + c] === -1) n++;
    if (n > 0 && n < bestCount) { bestCount = n; bestLine = c; bestIsRow = false; }
  }
  if (bestLine < 0) return -1;
  if (bestIsRow) {
    for (let c = 0; c < W; c++) if (g[bestLine * W + c] === -1) return bestLine * W + c;
  } else {
    for (let r = 0; r < H; r++) if (g[r * W + bestLine] === -1) return r * W + bestLine;
  }
  return -1;
}
function dfsProbe(puz, g, work, dirty) {
  if (work.used >= work.cap) return null;
  const ls = lineSolve(puz, g, work, null, dirty);
  if (ls.status === 'contradiction') return null;
  if (ls.status === 'solved') return g;
  const pr = probe(puz, g, work);
  if (pr === 'contradiction') return null;
  if (pr === 'solved') return g;
  if (work.used >= work.cap) return null;
  const cell = pickBranchCell(puz, g);
  if (cell < 0) return g;
  const d = { rows: [Math.floor(cell / puz.W)], cols: [cell % puz.W] };
  for (const val of [1, 0]) {
    const t = g.slice(); t[cell] = val;
    const res = dfsProbe(puz, t, work, d);
    if (res) return res;
    if (work.used >= work.cap) return null;
  }
  return null;
}

// ---------- loopy belief propagation (cavity-corrected) ----------
// rowB/colB: Float64Array(N) factor-to-variable MESSAGES P(filled) from the
// row / column factor. Each sweep recomputes row messages using column
// messages as weights and vice versa, with damping. Known cells are forced
// 0/1. Beliefs used as weights are clamped away from exact 0/1 so a line
// can never be driven to zero total weight by the messages alone.
// Cavity correction: the line DP marginal for a cell includes that cell's
// own incoming message as a weight; the factor message is the marginal
// odds DIVIDED by the incoming weight odds (marginal odds = weight odds x
// intrinsic odds). Without this, messages double-count through the grid's
// short cycles and the beliefs go wildly overconfident.
// Returns the combined belief array (normalized product of the two
// messages), or null on contradiction. rowB/colB update in place.
function bpBeliefs(puz, g, rowB, colB, sweeps, damp, work) {
  const { W, H, rowClues, colClues } = puz;
  const N = W * H;
  const wF = LS.wF, wE = LS.wE;
  const clamp = (x) => (x < 1e-6 ? 1e-6 : x > 0.999999 ? 0.999999 : x);
  const odds = (p) => { const q = clamp(p); return q / (1 - q); };
  const prob = (o) => o / (1 + o);
  for (let s = 0; s < sweeps; s++) {
    if (work.used >= work.cap) break;
    let maxChange = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const i = r * W + c, gv = g[i];
        if (gv === 1) { wF[c] = 1; wE[c] = 0; }
        else if (gv === 0) { wF[c] = 0; wE[c] = 1; }
        else { const cb = clamp(colB[i]); wF[c] = cb; wE[c] = 1 - cb; }
      }
      const res = lineDP(W, rowClues[r], wF, wE, work, false);
      if (!res.ok) return null;
      const marg = res.marg;
      for (let c = 0; c < W; c++) {
        const i = r * W + c;
        if (g[i] !== -1) { rowB[i] = g[i]; continue; }
        const m = clamp(marg[c]);
        const msgOdds = (m / (1 - m)) / odds(colB[i]);
        const nb = prob(msgOdds);
        const d = Math.abs(nb - rowB[i]);
        if (d > maxChange) maxChange = d;
        rowB[i] = rowB[i] * (1 - damp) + nb * damp;
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        const i = r * W + c, gv = g[i];
        if (gv === 1) { wF[r] = 1; wE[r] = 0; }
        else if (gv === 0) { wF[r] = 0; wE[r] = 1; }
        else { const rb = clamp(rowB[i]); wF[r] = rb; wE[r] = 1 - rb; }
      }
      const res = lineDP(H, colClues[c], wF, wE, work, false);
      if (!res.ok) return null;
      const marg = res.marg;
      for (let r = 0; r < H; r++) {
        const i = r * W + c;
        if (g[i] !== -1) { colB[i] = g[i]; continue; }
        const m = clamp(marg[r]);
        const msgOdds = (m / (1 - m)) / odds(rowB[i]);
        const nb = prob(msgOdds);
        const d = Math.abs(nb - colB[i]);
        if (d > maxChange) maxChange = d;
        colB[i] = colB[i] * (1 - damp) + nb * damp;
      }
    }
    if (maxChange < 1e-4) break;
  }
  const bel = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (g[i] !== -1) { bel[i] = g[i]; continue; }
    const a = rowB[i], b = colB[i];
    const num = a * b, den = num + (1 - a) * (1 - b);
    bel[i] = den === 0 ? 0.5 : num / den;
  }
  return bel;
}

// ---------- BP-guided DFS (large tiers, after decimation stalls) ----------
// Branches on the most uncertain unknown cell by combined belief, trying
// the more likely value first. Beliefs refresh every 100 nodes. Probing
// runs only when few unknowns remain (cheap there, useless on big grids).
function dfsGuided(puz, g, work, rowB, colB, dirty) {
  let nodes = 0;
  function rec(g, dirty) {
    if (work.used >= work.cap) return null;
    const ls = lineSolve(puz, g, work, null, dirty);
    if (ls.status === 'contradiction') return null;
    if (ls.status === 'solved') return g;
    if (ls.unknown < 400) {
      const pr = probe(puz, g, work);
      if (pr === 'contradiction') return null;
      if (pr === 'solved') return g;
      if (work.used >= work.cap) return null;
    }
    nodes++;
    if (nodes % 100 === 1) {
      bpBeliefs(puz, g, rowB, colB, 4, 0.5, work);
      if (work.used >= work.cap) return null;
    }
    let best = -1, bestUnc = -1, bestBel = 0.5;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== -1) continue;
      const a = rowB[i], b = colB[i];
      const num = a * b, den = num + (1 - a) * (1 - b);
      const bel = den === 0 ? 0.5 : num / den;
      const unc = 0.5 - Math.abs(bel - 0.5);
      if (unc > bestUnc) { bestUnc = unc; best = i; bestBel = bel; }
    }
    if (best < 0) return g;
    const order = bestBel >= 0.5 ? [1, 0] : [0, 1];
    const d = { rows: [Math.floor(best / puz.W)], cols: [best % puz.W] };
    for (const val of order) {
      const t = g.slice(); t[best] = val;
      const res = rec(t, d);
      if (res) return res;
      if (work.used >= work.cap) return null;
    }
    return null;
  }
  return rec(g, dirty);
}

// ---------- BP + decimation solver (large tiers) ----------
// Decimation rounds: run BP, fix the most confident batch of cells, line
// solve, repeat. A contradiction restarts from scratch with perturbed
// beliefs (seeded). If decimation stalls, fall back to guided DFS.
function bpSolve(puz, g0, work, rng) {
  const N = puz.W * puz.H;
  const thresholds = [0.999, 0.995, 0.99];
  for (let restart = 0; restart < 2; restart++) {
    if (work.used >= work.cap) return null;
    let g = g0.slice();
    const ls = lineSolve(puz, g, work);
    if (ls.status === 'contradiction') return null;
    if (ls.status === 'solved') return g;
    const rowB = new Float64Array(N).fill(0.5);
    const colB = new Float64Array(N).fill(0.5);
    if (restart > 0) {
      for (let i = 0; i < N; i++) {
        if (g[i] === -1) {
          rowB[i] = 0.5 + (rng() - 0.5) * 0.3;
          colB[i] = 0.5 + (rng() - 0.5) * 0.3;
        }
      }
    }
    const threshold = thresholds[restart];
    let failed = false;
    for (let round = 0; round < 200; round++) {
      if (work.used >= work.cap) break;
      const bel = bpBeliefs(puz, g, rowB, colB, round === 0 ? 8 : 3, 0.5, work);
      if (!bel) break;
      const conf = [];
      for (let i = 0; i < N; i++) {
        if (g[i] !== -1) continue;
        if (bel[i] >= threshold || bel[i] <= 1 - threshold) conf.push(i);
      }
      if (!conf.length) break;
      conf.sort((a, b) => {
        const ca = Math.abs(bel[a] - 0.5), cb = Math.abs(bel[b] - 0.5);
        return cb - ca || a - b;
      });
      // Restart diversity: restart 0 takes the top batch by confidence;
      // later restarts take a seeded shuffle of the top 200 confident
      // cells, so a wrong fix in one attempt is not repeated in the next.
      let batch;
      if (restart === 0) {
        batch = conf.slice(0, 48);
      } else {
        const pool = conf.slice(0, 200);
        for (let i = pool.length - 1; i > 0; i--) {
          const j = Math.floor(rng() * (i + 1));
          const t = pool[i]; pool[i] = pool[j]; pool[j] = t;
        }
        batch = pool.slice(0, 48);
      }
      const rows = [], cols = [];
      const rSeen = new Uint8Array(puz.H), cSeen = new Uint8Array(puz.W);
      for (const i of batch) {
        g[i] = bel[i] >= 0.5 ? 1 : 0;
        const r = Math.floor(i / puz.W), c = i % puz.W;
        if (!rSeen[r]) { rSeen[r] = 1; rows.push(r); }
        if (!cSeen[c]) { cSeen[c] = 1; cols.push(c); }
      }
      const r = lineSolve(puz, g, work, null, { rows, cols });
      if (r.status === 'contradiction') { failed = true; break; }
      if (r.status === 'solved') return g;
    }
    if (failed) continue;
    if (work.used >= work.cap) return null;
    const res = dfsGuided(puz, g, work, rowB, colB);
    if (res) return res;
  }
  return null;
}

// ---------- driver ----------
function solveInstance(puz, work) {
  const cells = puz.W * puz.H;
  const g = new Int8Array(cells).fill(-1);
  const ls = lineSolve(puz, g, work);
  if (ls.status === 'solved') return g;
  if (ls.status === 'contradiction') return g;
  if (cells <= 2500) {
    const res = dfsProbe(puz, g, work);
    return res || g;
  }
  const rng = mulberry32(0x9E3779B9);
  const res = bpSolve(puz, g, work, rng);
  return res || g;
}

function main() {
  const IN = process.env.MAKEFUN_INPUT_DIR || '/input';
  const OUT = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const GLOBAL_CAP = 320000;
  const work = { used: 0, cap: GLOBAL_CAP };
  for (let k = 1; k <= 10; k++) {
    const id = 'i' + String(k).padStart(3, '0');
    const text = fs.readFileSync(path.join(IN, id, 'puzzle.txt'), 'utf8');
    const puz = parsePuzzle(text);
    const cells = puz.W * puz.H;
    const instCap = cells <= 900 ? 20000 : cells <= 2500 ? 150000 : 90000;
    work.cap = Math.min(GLOBAL_CAP, work.used + instCap);
    const g = solveInstance(puz, work);
    const outDir = path.join(OUT, id);
    fs.mkdirSync(outDir, { recursive: true });
    let out = '';
    for (let r = 0; r < puz.H; r++) {
      let line = '';
      for (let c = 0; c < puz.W; c++) line += g[r * puz.W + c] === 1 ? '#' : '.';
      out += line + '\n';
    }
    fs.writeFileSync(path.join(outDir, 'solution.txt'), out, 'utf8');
  }
}
main();
