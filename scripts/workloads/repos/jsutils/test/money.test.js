import { test } from "node:test";
import assert from "node:assert/strict";
import { formatCents } from "../src/money.js";

test("formats whole cents", () => {
  assert.equal(formatCents(1999), "$19.99");
});

test("pads single-digit cents", () => {
  assert.equal(formatCents(1905), "$19.05");
  assert.equal(formatCents(5), "$0.05");
});

test("keeps the sign", () => {
  assert.equal(formatCents(-250), "-$2.50");
});
