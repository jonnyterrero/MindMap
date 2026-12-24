import { test } from "node:test";
import assert from "node:assert/strict";
import {
  hapticsAvailable,
  hapticSelection,
  hapticSuccess,
} from "../lib/native-feedback";

// Tests run in Node (non-native), so every haptic call must be a safe no-op.

test("hapticsAvailable is false off the native shell", () => {
  assert.equal(hapticsAvailable(), false);
});

test("hapticSelection is a no-op that never throws off native", () => {
  assert.doesNotThrow(() => hapticSelection());
});

test("hapticSuccess is a no-op that never throws off native", () => {
  assert.doesNotThrow(() => hapticSuccess());
});
