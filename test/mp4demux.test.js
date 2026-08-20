/**
 * @fileoverview The plan-mode client demuxes backing clips itself (WebCodecs needs
 * EncodedVideoChunks, not a <video> element). The demuxer is the error-prone half and
 * the only half testable without a browser — a wrong sample table decodes to
 * plausible garbage, so check it against ffprobe on the real clips.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import path from 'path';
import { execFileSync } from 'child_process';
import { demux } from '../clients/web-compositor/mp4demux.js';

const LIB = process.env.DJEENI_BACKING_DIR
  || 'E:/git/meadowbee-interviews/backend/avatar_idle_angles/businesswoman55/library';

function clips(n) {
  return fs.readdirSync(LIB).filter((f) => f.endsWith('.mp4')).sort().slice(0, n)
    .map((f) => path.join(LIB, f));
}

function ffprobeFrames(file) {
  const out = execFileSync('ffprobe', [
    '-v', 'error', '-select_streams', 'v:0',
    '-show_entries', 'packet=pos,size,flags', '-of', 'json', file,
  ], { encoding: 'utf8', maxBuffer: 1 << 24 });
  return JSON.parse(out).packets;
}

test('demux matches ffprobe packet table on real backing clips', () => {
  const files = clips(3);
  assert.ok(files.length > 0, `no clips found in ${LIB}`);

  for (const f of files) {
    const ab = fs.readFileSync(f);
    const t = demux(ab.buffer.slice(ab.byteOffset, ab.byteOffset + ab.byteLength));
    const pkts = ffprobeFrames(f);

    assert.equal(t.samples.length, pkts.length,
      `${path.basename(f)}: sample count ${t.samples.length} vs ffprobe ${pkts.length}`);

    // Sample offsets and sizes must land exactly on the real packets — this is the
    // check that catches an stsc/stco expansion bug.
    for (let i = 0; i < pkts.length; i += 1) {
      assert.equal(t.samples[i].offset, Number(pkts[i].pos),
        `${path.basename(f)} sample ${i}: offset`);
      assert.equal(t.samples[i].size, Number(pkts[i].size),
        `${path.basename(f)} sample ${i}: size`);
    }

    // Keyframe flags must agree, or the decoder is fed a delta frame as a key.
    const probeKey = pkts.map((p) => String(p.flags).includes('K'));
    const mineKey = t.samples.map((s) => s.sync);
    assert.deepEqual(mineKey, probeKey, `${path.basename(f)}: keyframe flags`);

    assert.match(t.codec, /^avc1\.[0-9a-f]{6}$/, 'codec string shape');
    assert.ok(t.description.length > 7, 'avcC present');

    // These clips carry B-frames, so samples[] (decode order) is NOT in presentation
    // order — measured cts in decode order: 80000, 240000, 160000, 120000...
    // In PRESENTATION order the spacing must be a clean 25 fps. This is why the
    // client indexes decoder output by timestamp instead of arrival order.
    const cts = t.samples.map((s) => s.cts).sort((a, b) => a - b);
    for (let i = 1; i < cts.length; i += 1) {
      assert.equal(cts[i] - cts[i - 1], 40000,
        `${path.basename(f)}: presentation spacing at ${i}`);
    }
    assert.ok(t.samples.some((s, i) => i > 0 && s.cts < t.samples[i - 1].cts),
      'expected B-frame reordering in decode order (guards the sort-by-timestamp path)');
  }
});

test('demux rejects what it cannot handle rather than guessing', () => {
  assert.throws(() => demux(new Uint8Array(64).buffer), /no moov|bad box/);
});
