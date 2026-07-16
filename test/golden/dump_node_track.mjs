/**
 * CLI shim for the A/B harness: compute the per-frame node track with the REAL JS
 * implementation (poseBins.js) so the pixel A/B also validates the hysteresis port.
 *
 *   node test/golden/dump_node_track.mjs <in.json>
 *
 * in.json: {nodes: [[y,p,r]...], poses: [[y,p,r]...], nFrames, nBacking}
 * stdout:  JSON array of node indices
 */
import fs from 'fs';
import { nodeTrack } from '../../api/services/poseBins.js';

const inp = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
process.stdout.write(JSON.stringify(nodeTrack(inp.nodes, inp.poses, inp.nFrames, inp.nBacking)));
