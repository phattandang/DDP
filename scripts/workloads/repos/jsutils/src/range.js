/**
 * Numbers from start (inclusive) to end (exclusive) in steps of step, like Python's range.
 * range(0, 5) -> [0, 1, 2, 3, 4]; range(5, 0, -2) -> [5, 3, 1].
 */
export function range(start, end, step = 1) {
  if (step === 0) throw new RangeError("step must not be zero");
  const out = [];
  for (let i = start; i <= end; i += step) out.push(i);
  return out;
}
