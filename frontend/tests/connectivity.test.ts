import { test } from "node:test";
import assert from "node:assert/strict";
import {
  connectedFromNetworkStatus,
  connectivitySource,
} from "../lib/connectivity";

test("connectivitySource prefers the Network plugin on native", () => {
  assert.equal(connectivitySource(true), "capacitor-network");
});

test("connectivitySource uses browser events on web", () => {
  assert.equal(connectivitySource(false), "web-events");
});

test("connectedFromNetworkStatus maps explicit states", () => {
  assert.equal(connectedFromNetworkStatus({ connected: true }), true);
  assert.equal(connectedFromNetworkStatus({ connected: false }), false);
});

test("connectedFromNetworkStatus treats absent/failed reads as offline", () => {
  assert.equal(connectedFromNetworkStatus(null), false);
  assert.equal(connectedFromNetworkStatus(undefined), false);
  assert.equal(connectedFromNetworkStatus({}), false);
});
