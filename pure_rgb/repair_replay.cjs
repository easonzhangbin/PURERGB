'use strict';

// Replay a verified final mask on *new* RGB pixels. This helper imports only
// the installed healer and TIFF codec; it never runs the defect detector and
// never edits the installed application or an existing signed review.
const fs = require('node:fs/promises');
const fsSync = require('node:fs');
const path = require('node:path');
const { setImmediate: yieldNow } = require('node:timers/promises');
const controller = new AbortController();
function cancel() {
  controller.abort();
  // The worker and helper share their cancellation process group. If the
  // Python owner is terminated too, its finally block cannot remove scratch.
  // Reclaim only this helper's strictly named, private temporary directory.
  const requestPath = path.resolve(process.argv[2] || '');
  const scratch = path.dirname(requestPath);
  if (path.basename(requestPath) === 'request.json' && path.basename(scratch).startsWith('.repair-replay-')) {
    try { fsSync.rmSync(scratch, {recursive: true, force: true}); } catch {}
  }
}
process.on('SIGTERM', cancel);
process.on('SIGINT', cancel);

function emit(value) { process.stdout.write(JSON.stringify(value) + '\n'); }
function tick() {
  if (controller.signal.aborted) throw new Error('除尘重放已取消');
  return yieldNow().then(() => {
    if (controller.signal.aborted) throw new Error('除尘重放已取消');
  });
}

async function main() {
  const request = JSON.parse(await fs.readFile(process.argv[2], 'utf8'));
  const root = path.resolve(request.backend);
  const { decodeTiffForWork, decodeTiff, encodeTiff } = require(path.join(root, 'src/tiff.cjs'));
  const source = await decodeTiffForWork(await fs.readFile(request.input));
  const coverage = decodeTiff(await fs.readFile(request.mask));
  const W = source.width, H = source.height, C = source.channels;
  if (source.depth !== 16 || C !== 3 || source.colorChannels !== 3 || source.alpha ||
      !source.icc?.length || coverage.width !== W || coverage.height !== H ||
      coverage.channels !== 1 || coverage.depth !== 8) throw new Error('除尘重放输入尺寸、RGB16、ICC或蒙版无效');
  const mask = new Uint8Array(coverage.data.length);
  let pixels = 0;
  for (let index = 0; index < mask.length; index++) {
    const active = coverage.data[index] ? 1 : 0;
    mask[index] = active;
    pixels += active;
  }
  emit({type: 'progress', fraction: 0.12, message: '按已确认蒙版重放修补', mask_pixels: pixels});
  let healed;
  if (W * H > 4_194_304) {
    const { healLarge } = require(path.join(root, 'vendor/film-dust/engine/bigheal.js'));
    const io = {
      read: async (x0, y0, x1, y1) => {
        await tick();
        const width = x1 - x0, out = new Uint16Array(width * (y1 - y0) * C);
        for (let y = y0; y < y1; y++) {
          out.set(source.data.subarray((y * W + x0) * C, (y * W + x1) * C), (y - y0) * width * C);
        }
        return out;
      },
      write: async (x0, y0, x1, y1, values) => {
        const width = x1 - x0;
        for (let y = y0; y < y1; y++) {
          source.data.set(values.subarray((y - y0) * width * C, (y - y0 + 1) * width * C), (y * W + x0) * C);
        }
        await tick();
      },
    };
    healed = await healLarge(mask, null, W, H, 1, W, H, C, io, {
      tick,
      progress: fraction => emit({type: 'progress', fraction: 0.12 + 0.72 * fraction, message: '按原像素分块重放修补'}),
    });
  } else {
    const { heal } = require(path.join(root, 'vendor/film-dust/engine/heal.js'));
    healed = await heal(source.data, W, H, C, mask, null,
      fraction => emit({type: 'progress', fraction: 0.12 + 0.72 * fraction, message: '重放已确认修补'}), tick);
  }
  await tick();
  await fs.writeFile(request.output, encodeTiff(source), {flag: 'wx', mode: 0o600});
  emit({type: 'result', mask_pixels: pixels, healed, detector_calls: 0,
    algorithm: W * H > 4_194_304 ? 'PURE Neg healLarge k=1' : 'PURE Neg heal'});
}

// The live preview owner supplies native RGB16 and 8-bit mask bytes over one
// private socket. EOF releases the resident process if its owner disappears.
async function previewLoop(fd) {
  const { heal } = require(path.join(process.cwd(), 'vendor/film-dust/engine/heal.js'));
  function read(size, allowEof = false) {
    const bytes = Buffer.allocUnsafeSlow(size);
    for (let offset = 0; offset < size;) {
      const count = fsSync.readSync(fd, bytes, offset, size - offset, null);
      if (!count) {
        if (allowEof && offset === 0) return null;
        throw new Error('Incomplete preview repair request');
      }
      offset += count;
    }
    return bytes;
  }
  function write(bytes) {
    for (let offset = 0; offset < bytes.length;) {
      offset += fsSync.writeSync(fd, bytes, offset, bytes.length - offset);
    }
  }
  for (;;) {
    const header = read(8, true);
    if (!header) return;
    const width = header.readUInt32LE(0), height = header.readUInt32LE(4);
    const count = width * height;
    if (count < 1 || count > 4_194_304) throw new Error('Invalid preview repair size');
    const bytes = read(count * 6);
    const data = new Uint16Array(bytes.buffer, bytes.byteOffset, count * 3);
    const mask = read(count);
    for (let index = 0; index < count; index++) mask[index] = mask[index] ? 1 : 0;
    const healed = await heal(data, width, height, 3, mask, null, () => {}, tick);
    const metadata = Buffer.from(JSON.stringify({algorithm: 'PURE Neg heal', detector_calls: 0, healed}));
    const size = Buffer.alloc(4);
    size.writeUInt32LE(metadata.length);
    write(size);
    write(metadata);
    write(bytes);
  }
}

const task = process.argv[2] === '--preview-fd' ? previewLoop(Number(process.argv[3])) : main();
task.catch(error => {
  emit({type: 'error', message: error.message || String(error)});
  process.exitCode = 1;
});
