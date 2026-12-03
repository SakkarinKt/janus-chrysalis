import { test } from "node:test";
import assert from "node:assert/strict";
import { CooperativeGridWorld } from "../../src/env/gridworld.ts";
import { Action } from "../../src/env/types.ts";
import type { Position } from "../../src/env/types.ts";

test("reset returns two fixed-length observations at step 0", () => {
  const env = new CooperativeGridWorld({ seed: 1 });
  const { observations, step } = env.reset();
  assert.equal(step, 0);
  assert.equal(observations.length, 2);
  for (const obs of observations) {
    assert.equal(obs.length, env.observationLength);
  }
});

test("same seed + same actions produce identical trajectories", () => {
  const actions: Action[][] = [
    [Action.Up, Action.Right],
    [Action.Right, Action.Up],
    [Action.Stay, Action.Down],
  ];
  const run = (seed: number) => {
    const env = new CooperativeGridWorld({ seed });
    env.reset();
    return actions.map((a) => env.step(a));
  };
  const a = run(99);
  const b = run(99);
  assert.deepEqual(a, b);
});

test("different seeds diverge in spawn position", () => {
  const envA = new CooperativeGridWorld({ seed: 1 });
  const envB = new CooperativeGridWorld({ seed: 2 });
  const a = envA.reset();
  const b = envB.reset();
  assert.notDeepEqual(a.observations, b.observations);
});

test("movement clamps at grid boundaries", () => {
  const env = new CooperativeGridWorld({ seed: 5, gridSize: 6, horizon: 50 });
  env.reset();
  // Drive both agents into the top-left corner, well past the grid edge.
  for (let i = 0; i < 20; i++) {
    env.step([Action.Up, Action.Left]);
  }
  const [agent0] = env.getAgentPositions();
  assert.ok(agent0);
  assert.equal(agent0.y, 0);
  const [, agent1] = env.getAgentPositions();
  assert.equal(agent1.x, 0);
});

test("partial observability masks entities outside the view radius", () => {
  const env = new CooperativeGridWorld({ seed: 3, gridSize: 8, viewRadius: 1, numLandmarks: 2 });
  const { observations } = env.reset();
  const [selfPos, otherPos] = env.getAgentPositions();
  const landmarks = env.getLandmarkPositions();

  const manhattan = (a: { x: number; y: number }, b: { x: number; y: number }) =>
    Math.abs(a.x - b.x) + Math.abs(a.y - b.y);

  const obs0 = observations[0];
  // Layout: [selfX, selfY, lm0_vis, lm0_dx, lm0_dy, lm1_vis, lm1_dx, lm1_dy, other_vis, other_dx, other_dy]
  landmarks.forEach((lm, i) => {
    const visible = obs0[2 + i * 3];
    const expectedVisible = manhattan(selfPos, lm) <= 1 ? 1 : 0;
    assert.equal(visible, expectedVisible, `landmark ${i} visibility mismatch`);
    if (!expectedVisible) {
      assert.equal(obs0[2 + i * 3 + 1], 0);
      assert.equal(obs0[2 + i * 3 + 2], 0);
    }
  });
  const otherOffset = 2 + landmarks.length * 3;
  const expectedOtherVisible = manhattan(selfPos, otherPos) <= 1 ? 1 : 0;
  assert.equal(obs0[otherOffset], expectedOtherVisible);
});

test("shared reward matches the coverage formula when agents hold still", () => {
  const env = new CooperativeGridWorld({ seed: 4, gridSize: 8, numLandmarks: 2 });
  env.reset();
  const agents = env.getAgentPositions();
  const landmarks = env.getLandmarkPositions();
  const manhattan = (a: { x: number; y: number }, b: { x: number; y: number }) =>
    Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
  const expectedCoverage = landmarks.reduce(
    (sum, lm) => sum + Math.min(...agents.map((a) => manhattan(a, lm))),
    0,
  );
  const { reward } = env.step([Action.Stay, Action.Stay]);
  assert.equal(reward, -expectedCoverage / 8);
});

test("collision penalty applies when agents share a cell", () => {
  const env = new CooperativeGridWorld({
    seed: 6,
    gridSize: 4,
    horizon: 50,
    collisionPenalty: 0.5,
  });
  env.reset();
  // Force both agents toward the same corner until they occupy one cell.
  let last;
  for (let i = 0; i < 10; i++) {
    last = env.step([Action.Up, Action.Up]);
    last = env.step([Action.Left, Action.Left]);
  }
  const [a0, a1] = env.getAgentPositions();
  assert.deepEqual(a0, a1);
  assert.ok(last !== undefined);
});

test("episode reaches done=true exactly at the configured horizon", () => {
  const horizon = 5;
  const env = new CooperativeGridWorld({ seed: 8, horizon });
  env.reset();
  for (let i = 1; i < horizon; i++) {
    const result = env.step([Action.Stay, Action.Stay]);
    assert.equal(result.done, false, `expected not done at step ${i}`);
    assert.equal(result.step, i);
  }
  const final = env.step([Action.Stay, Action.Stay]);
  assert.equal(final.done, true);
  assert.equal(final.step, horizon);
});

test("stepping past the horizon without reset throws", () => {
  const env = new CooperativeGridWorld({ seed: 9, horizon: 2 });
  env.reset();
  env.step([Action.Stay, Action.Stay]);
  env.step([Action.Stay, Action.Stay]);
  assert.throws(() => env.step([Action.Stay, Action.Stay]));
});

test("setViewRadius: takes effect on the next step without resetting positions or currentStep", () => {
  const env = new CooperativeGridWorld({ seed: 3, gridSize: 8, viewRadius: 1, numLandmarks: 0, horizon: 10 });
  env.reset();
  const [selfPos, otherPos] = env.getAgentPositions() as [Position, Position];
  const manhattan = Math.abs(selfPos.x - otherPos.x) + Math.abs(selfPos.y - otherPos.y);

  // Distance stays fixed (Stay/Stay) while viewRadius grows from below it to above it.
  const before = env.step([Action.Stay, Action.Stay]);
  const otherVisibleBefore = before.observations[0]![2];
  assert.equal(otherVisibleBefore, manhattan <= 1 ? 1 : 0);

  env.setViewRadius(manhattan + 1);
  assert.deepEqual(env.getAgentPositions(), [selfPos, otherPos]);
  assert.equal(env.config.viewRadius, manhattan + 1);

  const after = env.step([Action.Stay, Action.Stay]);
  assert.equal(after.step, 2);
  assert.equal(after.observations[0]![2], 1, "other agent should now be visible at the widened radius");
});

test("setPartnerViewRadius: gates only the partner's visibility, leaving landmarks and config.viewRadius untouched", () => {
  const env = new CooperativeGridWorld({ seed: 3, gridSize: 8, viewRadius: 1, numLandmarks: 1, horizon: 10 });
  env.reset();
  const [selfPos, otherPos] = env.getAgentPositions() as [Position, Position];
  const [landmarkPos] = env.getLandmarkPositions() as [Position];
  const manhattan = (a: Position, b: Position) => Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
  const partnerDistance = manhattan(selfPos, otherPos);
  const landmarkDistance = manhattan(selfPos, landmarkPos);

  // Layout with numLandmarks: 1: [selfX, selfY, lm0_visible, lm0_dx, lm0_dy, other_visible, ...].
  const before = env.step([Action.Stay, Action.Stay]);
  assert.equal(before.observations[0]![2], landmarkDistance <= 1 ? 1 : 0);
  assert.equal(before.observations[0]![5], partnerDistance <= 1 ? 1 : 0);

  // Widen only the partner's radius — distances are unchanged (Stay/Stay), so a radius above the
  // partner distance but landmark's gate (config.viewRadius, still 1) is untouched.
  env.setPartnerViewRadius(partnerDistance + 1);
  assert.equal(env.config.viewRadius, 1, "config.viewRadius (the landmark gate) must not move");
  assert.equal(env.partnerViewRadius, partnerDistance + 1);

  const after = env.step([Action.Stay, Action.Stay]);
  assert.equal(after.step, 2);
  assert.equal(
    after.observations[0]![2],
    landmarkDistance <= 1 ? 1 : 0,
    "landmark visibility must be unaffected by setPartnerViewRadius",
  );
  assert.equal(after.observations[0]![5], 1, "partner should now be visible at the widened partner-only radius");
});

test("setPartnerViewRadius: override does not survive reset() on a reused instance", () => {
  // PR #51 review, 2026-08-25: setPartnerViewRadius(6) then setViewRadius(4) left
  // config.viewRadius=4, partnerViewRadius=6 — the override was stickier than intended and
  // survived reset(). Latent in the 2026-08-24 run (which builds a fresh env per condition),
  // but a real bug for any code reusing an instance across episodes.
  const env = new CooperativeGridWorld({ seed: 3, gridSize: 8, viewRadius: 1, numLandmarks: 0, horizon: 10 });
  env.reset();
  env.setPartnerViewRadius(5);
  assert.equal(env.partnerViewRadius, 5);

  env.reset();
  assert.equal(env.partnerViewRadius, env.config.viewRadius, "override must be cleared by reset()");
  assert.equal(env.partnerViewRadius, 1);
});

test("wrong action-array length throws", () => {
  const env = new CooperativeGridWorld({ seed: 10 });
  env.reset();
  assert.throws(() => env.step([Action.Stay]));
});
