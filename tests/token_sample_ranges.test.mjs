import assert from "node:assert/strict";
import test from "node:test";
import { tokenSampleRanges } from "../examples/token_sample_ranges.mjs";

const ids = new BigInt64Array([0n, 13n, 17n, 0n]);
const frames = new BigInt64Array([2n, 3n, 1n, 4n]);
const length = 6000;

test("retains time for both sentinels without returning their ranges", () => {
  assert.deepEqual(tokenSampleRanges(frames, ids, length), [
    { start: 1200, end: 3000 }, { start: 3000, end: 3600 },
  ]);
});

test("subtracts exact head trim and clamps both ends to retained samples", () => {
  assert.deepEqual(tokenSampleRanges(frames, ids, length, 1511, 2502), [
    { start: 0, end: 1489 }, { start: 1489, end: 1987 },
  ]);
  assert.deepEqual(tokenSampleRanges(frames, ids, length, 3100), [
    { start: 0, end: 0 }, { start: 0, end: 500 },
  ]);
  assert.deepEqual(tokenSampleRanges(frames, ids, length, 0, 3200), [
    { start: 1200, end: 2800 }, { start: 2800, end: 2800 },
  ]);
});

test("rejects unavailable, mismatched or malformed tensors", () => {
  for (const bad of [undefined, [2, 3, 1, 4], frames.slice(1), new BigInt64Array([2n, 4n, 0n, 4n]),
                     new BigInt64Array([2n, 5n, -1n, 4n]), new BigInt64Array([2n, 3n, 1n, 2n ** 62n])]) {
    assert.equal(tokenSampleRanges(bad, ids, length), null);
  }
  for (const bad of [undefined, ids.slice(1), frames, new BigInt64Array([0n, 0n, 13n, 0n])]) {
    assert.equal(tokenSampleRanges(frames, bad, length), null);
  }
  for (const size of [2, 512, 513]) {
    const tokens = new BigInt64Array(size).fill(1n, 1, size - 1);
    const result = tokenSampleRanges(new BigInt64Array(size).fill(1n), tokens, size * 600);
    assert.equal(result?.length ?? null, size === 512 ? 510 : null);
  }
});

test("requires a matching sample total and valid integer trims", () => {
  for (const bad of [5999, 6001, -1, 0, NaN, Infinity, 1.5, "6000", 2 ** 53]) {
    assert.equal(tokenSampleRanges(frames, ids, bad), null);
  }
  for (const bad of [-1, 6001, NaN, Infinity, 1.5, "1", 2 ** 53]) {
    assert.equal(tokenSampleRanges(frames, ids, length, bad), null);
    assert.equal(tokenSampleRanges(frames, ids, length, 0, bad), null);
  }
  assert.equal(tokenSampleRanges(frames, ids, length, 3001, 3000), null);
});
