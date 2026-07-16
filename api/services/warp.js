/**
 * @fileoverview Plan-mode math: the JS twin of the compositor's per-frame lip pick
 * (lip_pack.pick over the pack index) and affine placement (_prep's rotation/
 * translation/widen), producing full-frame 2x3 matrices a browser applies directly.
 * planQuality "affine" (v1): the chin warp and lighting weld are NOT reproduced
 * client-side — documented quality delta, staged behind planQuality.
 */

/** Nearest available entry for (node, viseme, openness) with the compositor's
 * fallback chain. Returns {entry, fellBack}. */
export function pickEntry(lipIndex, node, viseme, openness) {
  let cands = lipIndex.get(`${node}:${viseme}`);
  let fellBack = false;
  if (!cands || !cands.length) {
    fellBack = true;
    cands = [];
    for (const [key, lst] of lipIndex) {
      if (key.split(':')[1] === viseme) cands.push(...lst);
    }
  }
  if (!cands.length) {
    cands = lipIndex.get(`${node}:sil`) || [...lipIndex.values()][0];
  }
  let best = cands[0];
  let bestD = Infinity;
  for (const e of cands) {
    const d = Math.abs(e.openness - openness);
    if (d < bestD) { bestD = d; best = e; }
  }
  return { entry: best, fellBack };
}

/** Rest-spread per node from each node's widest sil entry set (mirrors the
 * compositor's _rest_spread built from sil entries). */
export function restSpreads(lipIndex) {
  const out = new Map();
  for (const [key, lst] of lipIndex) {
    const [node, vis] = key.split(':');
    if (vis !== 'sil') continue;
    for (const e of lst) {
      if (e.spread) out.set(Number(node), Number(e.spread));
    }
  }
  return out;
}

const WIDEN_X = 1.12;
const SPREAD_CLAMP = 1.08;

/**
 * Full-frame affine for one lip frame — the compositor's _prep math:
 * scale lip→box, rotate by roll delta about the anchor, translate anchor→tracked
 * mouth, widen/clamp about the anchor, then offset into the full frame.
 * Returns [a, b, c, d, e, f] for  x' = a·x + c·y + e,  y' = b·x + d·y + f
 * (canvas setTransform order), mapping LIP-FRAME pixels to FULL-FRAME pixels.
 */
export function lipAffine(entry, box, center, roll, restSpread) {
  const [y1, y2, x1, x2] = box;
  const W = x2 - x1;
  const H = y2 - y1;
  const sx = W / entry.w;
  const sy = H / entry.h;
  const srcX = entry.mouth[0] * sx;
  const srcY = entry.mouth[1] * sy;
  const tgtX = center[0] - x1;
  const tgtY = center[1] - y1;
  const dRoll = (roll - (entry.roll ?? 0)) * (Math.PI / 180);

  // cv2.getRotationMatrix2D(src, -dRoll, 1): rotation by +dRoll in image coords
  // (cv2's angle is CCW-positive with y down ⇒ negate twice = cos/sin of dRoll).
  const cos = Math.cos(dRoll);
  const sin = Math.sin(dRoll);
  // R about (srcX, srcY), then translate (tgt − src):
  // M = T(tgt-src) · T(src) · R · T(-src)
  let a = cos; let b = sin; let c = -sin; let d = cos;
  let e = srcX - (cos * srcX - sin * srcY) + (tgtX - srcX);
  let f = srcY - (sin * srcX + cos * srcY) + (tgtY - srcY);

  // Horizontal widen/clamp about the anchor: pre-multiply by S in source space.
  let widen = WIDEN_X;
  if (restSpread && entry.spread) {
    const over = entry.spread / (restSpread * SPREAD_CLAMP);
    if (over > 1.0) widen /= over;
  }
  if (widen !== 1.0) {
    // S: x → widen·x + (1−widen)·srcX  (in box coords, about the anchor)
    const se = (1 - widen) * srcX;
    // compose M·S: columns transform — a,b scale by widen; e,f add M·[se,0]
    e += a * se;
    f += b * se;
    a *= widen;
    b *= widen;
  }

  // Prepend the lip→box scaling (x_box = sx·x_lip), then offset to full frame.
  return [a * sx, b * sx, c * sy, d * sy, e + x1, f + y1];
}
