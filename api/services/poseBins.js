import { FRAME_REPEAT } from './schedule.js';
/**
 * @fileoverview Per-frame head pose + lip-library pose-bin (node) selection.
 * Ports of mouth-video-fixes prototype/pose_track.py (poses_for lerp) and the
 * node-hysteresis logic from composite_lips.py (_node_for). The hysteresis must
 * match the Python compositor bit-for-bit (A/B gate): nearest (yaw,pitch) node,
 * switching only when another node stays >0.5° closer for 2+ frames.
 */

/**
 * Per-frame (yaw,pitch,roll) degrees across a path's clips — lerp of each clip's
 * manifest start_deg → achieved_deg (fallback end_deg). Manifest entries come from
 * the avatar registry (libraries.js keeps clips.json in memory).
 * @param {object} avatar registry entry
 * @param {Array<object>} clips chosen clip manifest entries (planner.buildPath)
 * @returns {Float64Array[]} array of [yaw,pitch,roll] per frame
 */
export function posesFor(avatar, clips) {
  const n = Number(avatar.manifest.nframes ?? 75);
  const out = [];
  for (const c of clips) {
    const p0 = c.start_deg;
    const p1 = c.achieved_deg || c.end_deg;
    for (let i = 0; i < n; i += 1) {
      const t = n === 1 ? 0 : i / (n - 1);
      out.push([
        p0[0] * (1 - t) + p1[0] * t,
        p0[1] * (1 - t) + p1[1] * t,
        p0[2] * (1 - t) + p1[2] * t,
      ]);
    }
  }
  return out;
}

/**
 * Per-output-frame lip-library node picks with hysteresis, over the backing frames
 * the compositor will actually show (ping-pong indexed). Mirrors composite_lips.py:
 * cur/cand state advances ONCE per output frame.
 * @param {number[][]} nodes lip library pose bins [[yaw,pitch,roll],...]
 * @param {Array<number[]>} poses per-backing-frame [yaw,pitch,roll]
 * @param {number} nFrames output frame count
 * @param {number} nBacking backing frame count
 * @returns {number[]} node index per output frame
 */
export function nodeTrack(nodes, poses, nFrames, nBacking, frameRepeat = FRAME_REPEAT) {
  const pingpong = (i, n) => {
    if (n <= 1) return 0;
    const per = 2 * n - 2;
    const k = i % per;
    return k < n ? k : per - k;
  };
  const nearest = (i) => {
    const p = poses[Math.min(i, poses.length - 1)];
    let best = 0;
    let bestC = Infinity;
    for (let k = 0; k < nodes.length; k += 1) {
      const dy = nodes[k][0] - p[0];
      const dp = nodes[k][1] - p[1];
      const c = dy * dy + dp * dp;
      if (c < bestC) { bestC = c; best = k; }
    }
    return best;
  };

  // Backing frames advance at BACKING_FPS while output runs at FPS, so the backing
  // index steps once per FRAME_REPEAT output frames — each backing frame (and its
  // head pose) is held while the lips update. Must match compositor._pingpong.
  let curNode = nearest(pingpong(0, nBacking));
  let candNode = 0;
  let candRun = 0;
  const out = [];
  let prevI = -1;
  for (let j = 0; j < nFrames; j += 1) {
    const i = pingpong(Math.floor(j / frameRepeat), nBacking);
    // The hysteresis counts BACKING frames, not output frames. While a backing frame is
    // held (FRAME_REPEAT output frames at 50fps) the head pose is literally unchanged,
    // so running the confirm again would halve the documented 0.5deg/2-frame debounce
    // and make pose-bin switching jumpier — the pale-lips / node-fallback bug class.
    if (i === prevI) {
      out.push(curNode);
      continue;
    }
    prevI = i;
    const best = nearest(i);
    if (best === curNode) {
      candRun = 0;
    } else {
      const p = poses[Math.min(i, poses.length - 1)];
      const dist = (k) => Math.sqrt((nodes[k][0] - p[0]) ** 2 + (nodes[k][1] - p[1]) ** 2);
      if (dist(curNode) - dist(best) > 0.5) {
        if (best === candNode) {
          candRun += 1;
        } else {
          candNode = best;
          candRun = 1;
        }
        if (candRun >= 2) {
          curNode = best;
          candRun = 0;
        }
      } else {
        candRun = 0;
      }
    }
    out.push(curNode);
  }
  return out;
}
