/**
 * @fileoverview Minimal MP4 sample demuxer — enough to feed WebCodecs VideoDecoder,
 * no external dependency.
 *
 * Scope is deliberately narrow: the backing clips are a closed corpus (one encoder,
 * progressive non-fragmented MP4, single h264 track, 3 s / 75 frames), so this parses
 * exactly the boxes needed to turn a file into a sample table and an avcC decoder
 * config. Anything outside that shape throws rather than guessing — a wrong sample
 * table decodes to plausible-looking garbage, which is far worse than a clear error.
 *
 * Runs unmodified in the browser and in Node (test/mp4demux.test.js checks it against
 * real clips + ffprobe), which is the point: the error-prone half is the demuxer, and
 * that half is testable without a browser.
 */

const FOURCC = (v, o) => String.fromCharCode(v[o], v[o + 1], v[o + 2], v[o + 3]);

/** Walk the boxes at [start, end), calling fn(type, payloadStart, payloadEnd). */
function boxes(u8, start, end, fn) {
  let p = start;
  while (p + 8 <= end) {
    const dv = new DataView(u8.buffer, u8.byteOffset + p, 8);
    let size = dv.getUint32(0);
    const type = FOURCC(u8, p + 4);
    let head = 8;
    if (size === 1) { // 64-bit largesize
      const d2 = new DataView(u8.buffer, u8.byteOffset + p + 8, 8);
      size = Number(d2.getBigUint64(0));
      head = 16;
    } else if (size === 0) {
      size = end - p; // to end of file
    }
    if (size < head || p + size > end) throw new Error(`bad box ${type} size ${size} at ${p}`);
    fn(type, p + head, p + size);
    p += size;
  }
}

function find(u8, start, end, path) {
  let range = [start, end];
  for (const want of path) {
    let hit = null;
    boxes(u8, range[0], range[1], (type, s, e) => { if (!hit && type === want) hit = [s, e]; });
    if (!hit) return null;
    range = hit;
  }
  return range;
}

/**
 * @param {ArrayBuffer} ab a whole progressive MP4
 * @returns {{codec: string, description: Uint8Array, timescale: number,
 *            samples: Array<{offset:number,size:number,cts:number,duration:number,sync:boolean}>}}
 *          timestamps and durations in MICROSECONDS (what EncodedVideoChunk wants)
 */
export function demux(ab) {
  const u8 = new Uint8Array(ab);
  const dv = new DataView(ab);

  if (find(u8, 0, u8.length, ['moof'])) {
    throw new Error('fragmented MP4 (moof) — this demuxer handles progressive files only');
  }
  const moov = find(u8, 0, u8.length, ['moov']);
  if (!moov) throw new Error('no moov box — not a progressive MP4');

  // Pick the video trak: the one whose stsd carries an avc1/avc3 entry.
  let vid = null;
  boxes(u8, moov[0], moov[1], (type, s, e) => {
    if (type !== 'trak' || vid) return;
    const stsd = find(u8, s, e, ['mdia', 'minf', 'stbl', 'stsd']);
    if (!stsd) return;
    let isAvc = false;
    boxes(u8, stsd[0] + 8, stsd[1], (t2) => { if (t2 === 'avc1' || t2 === 'avc3') isAvc = true; });
    if (isAvc) vid = [s, e];
  });
  if (!vid) throw new Error('no h264 video track');

  const mdhd = find(u8, vid[0], vid[1], ['mdia', 'mdhd']);
  if (!mdhd) throw new Error('no mdhd');
  const mdhdVer = dv.getUint8(mdhd[0]);
  const timescale = mdhdVer === 1 ? dv.getUint32(mdhd[0] + 20) : dv.getUint32(mdhd[0] + 12);

  const stbl = find(u8, vid[0], vid[1], ['mdia', 'minf', 'stbl']);
  const need = (n) => {
    const b = find(u8, stbl[0], stbl[1], [n]);
    if (!b) throw new Error(`missing ${n}`);
    return b;
  };

  // avcC lives inside the avc1 sample entry (after its 78-byte header).
  const stsd = need('stsd');
  let avcC = null;
  let codec = null;
  boxes(u8, stsd[0] + 8, stsd[1], (t2, s2, e2) => {
    if (t2 !== 'avc1' && t2 !== 'avc3') return;
    boxes(u8, s2 + 78, e2, (t3, s3, e3) => {
      if (t3 === 'avcC') {
        avcC = u8.subarray(s3, e3);
        codec = `avc1.${[...avcC.subarray(1, 4)].map((x) => x.toString(16).padStart(2, '0')).join('')}`;
      }
    });
  });
  if (!avcC) throw new Error('no avcC decoder config');

  // stsz: sample sizes
  const stsz = need('stsz');
  const uniform = dv.getUint32(stsz[0] + 4);
  const count = dv.getUint32(stsz[0] + 8);
  const sizes = new Array(count);
  for (let i = 0; i < count; i += 1) {
    sizes[i] = uniform || dv.getUint32(stsz[0] + 12 + i * 4);
  }

  // stco/co64: chunk offsets
  let chunkOffs = [];
  const stco = find(u8, stbl[0], stbl[1], ['stco']);
  const co64 = find(u8, stbl[0], stbl[1], ['co64']);
  if (stco) {
    const n = dv.getUint32(stco[0] + 4);
    for (let i = 0; i < n; i += 1) chunkOffs.push(dv.getUint32(stco[0] + 8 + i * 4));
  } else if (co64) {
    const n = dv.getUint32(co64[0] + 4);
    for (let i = 0; i < n; i += 1) chunkOffs.push(Number(dv.getBigUint64(co64[0] + 8 + i * 8)));
  } else {
    throw new Error('missing stco/co64');
  }

  // stsc: sample-to-chunk runs -> samples per chunk, expanded
  const stsc = need('stsc');
  const nRuns = dv.getUint32(stsc[0] + 4);
  const runs = [];
  for (let i = 0; i < nRuns; i += 1) {
    const o = stsc[0] + 8 + i * 12;
    runs.push({ first: dv.getUint32(o), perChunk: dv.getUint32(o + 4) });
  }
  const offsets = new Array(count);
  let si = 0;
  for (let r = 0; r < runs.length && si < count; r += 1) {
    const lastChunk = r + 1 < runs.length ? runs[r + 1].first - 1 : chunkOffs.length;
    for (let c = runs[r].first; c <= lastChunk && si < count; c += 1) {
      let off = chunkOffs[c - 1];
      for (let k = 0; k < runs[r].perChunk && si < count; k += 1) {
        offsets[si] = off;
        off += sizes[si];
        si += 1;
      }
    }
  }
  if (si !== count) throw new Error(`sample table incomplete: ${si}/${count}`);

  // stts: decode deltas -> per-sample dts + duration
  const stts = need('stts');
  const nStts = dv.getUint32(stts[0] + 4);
  const durs = new Array(count);
  let idx = 0;
  let dts = 0;
  const dtsArr = new Array(count);
  for (let i = 0; i < nStts; i += 1) {
    const o = stts[0] + 8 + i * 8;
    const cnt = dv.getUint32(o);
    const delta = dv.getUint32(o + 4);
    for (let k = 0; k < cnt && idx < count; k += 1) {
      dtsArr[idx] = dts;
      durs[idx] = delta;
      dts += delta;
      idx += 1;
    }
  }

  // ctts: presentation offsets (present when the encoder emitted B-frames)
  const ctts = find(u8, stbl[0], stbl[1], ['ctts']);
  const cto = new Array(count).fill(0);
  if (ctts) {
    const nC = dv.getUint32(ctts[0] + 4);
    let j = 0;
    for (let i = 0; i < nC; i += 1) {
      const o = ctts[0] + 8 + i * 8;
      const cnt = dv.getUint32(o);
      const off = dv.getInt32(o + 4); // signed in v1, and v0 values fit anyway
      for (let k = 0; k < cnt && j < count; k += 1) { cto[j] = off; j += 1; }
    }
  }

  // stss: sync samples. Absent => every sample is a keyframe.
  const stss = find(u8, stbl[0], stbl[1], ['stss']);
  const sync = new Array(count).fill(!stss);
  if (stss) {
    const n = dv.getUint32(stss[0] + 4);
    for (let i = 0; i < n; i += 1) sync[dv.getUint32(stss[0] + 8 + i * 4) - 1] = true;
  }

  const US = 1e6 / timescale;
  const samples = new Array(count);
  for (let i = 0; i < count; i += 1) {
    samples[i] = {
      offset: offsets[i],
      size: sizes[i],
      cts: Math.round((dtsArr[i] + cto[i]) * US),
      duration: Math.round(durs[i] * US),
      sync: sync[i],
    };
  }
  return { codec, description: avcC, timescale, samples };
}
