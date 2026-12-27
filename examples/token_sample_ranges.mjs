// Predicted [start, end) samples per interior token in a trimmed 24 kHz clip.
// Return null if timing is unavailable or inconsistent with the audio.
export function tokenSampleRanges(durations, inputIds, sampleCount, trimStart = 0, trimEnd = 0) {
  if (!(durations instanceof BigInt64Array) || !(inputIds instanceof BigInt64Array) ||
      durations.length !== inputIds.length || inputIds.length < 3 || inputIds.length > 512 ||
      inputIds[0] !== 0n || inputIds.at(-1) !== 0n) return null;

  if (![sampleCount, trimStart, trimEnd].every(Number.isSafeInteger) ||
      trimStart < 0 || trimEnd < 0 || trimStart > sampleCount - trimEnd) return null;

  const retained = sampleCount - trimStart - trimEnd;
  const ranges = [];
  let position = 0n;
  let start = 0;
  for (let i = 0; i < durations.length; i++) {
    const frames = durations[i];
    if (frames <= 0n) return null;
    position += frames * 600n;
    if (position > sampleCount) return null;
    const end = Math.max(0, Math.min(retained, Number(position) - trimStart));
    // Both boundary tokens consume time, but neither gets a range.
    if (i > 0 && i < durations.length - 1) {
      if (inputIds[i] <= 0n) return null;
      ranges.push({ start, end });
    }
    start = end;
  }
  return Number(position) === sampleCount ? ranges : null;
}
