import { test } from "node:test";
import assert from "node:assert/strict";
import { range } from "../src/range.js";

test("counts up and excludes the end", () => {
  assert.deepEqual(range(0, 5), [0, 1, 2, 3, 4]);
});

test("supports a step", () => {
  assert.deepEqual(range(0, 10, 3), [0, 3, 6, 9]);
});

test("counts down with a negative step", () => {
  assert.deepEqual(range(5, 0, -2), [5, 3, 1]);
});

test("rejects a zero step", () => {
  assert.throws(() => range(0, 3, 0), RangeError);
});
