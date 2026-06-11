import { test } from "node:test";
import assert from "node:assert/strict";
import { MockDiseaseDetector } from "./diseaseDetection.js";

test("mock detector returns the enriched DiagnosisResult shape", async () => {
  const detector = new MockDiseaseDetector();
  const result = await detector.predict({ image: Buffer.from("fake-image") });

  assert.equal(result.provider, "mock");
  assert.ok(result.disease.length > 0);
  assert.ok(result.confidence >= 0.78 && result.confidence <= 0.99);
  assert.ok(["healthy", "diseased", "uncertain"].includes(result.status));
  assert.ok(["low", "moderate", "high"].includes(result.severity));
  assert.ok(Array.isArray(result.advice));
  assert.ok(Array.isArray(result.suggestions));
  assert.equal(result.modelTrained, false);
  assert.ok(typeof result.safetyNote === "string" && result.safetyNote.length > 0);
});

test("mock detector is deterministic for the same image", async () => {
  const detector = new MockDiseaseDetector();
  const img = Buffer.from("same-bytes-every-time");
  const a = await detector.predict({ image: img });
  const b = await detector.predict({ image: img });

  assert.equal(a.disease, b.disease);
  assert.equal(a.confidence, b.confidence);
});

test("diseased result carries a treatment with a picture URL; healthy carries suggestions", async () => {
  const detector = new MockDiseaseDetector();
  // Probe several images to exercise both branches deterministically.
  let sawDiseased = false;
  let sawHealthy = false;
  for (let i = 0; i < 40 && !(sawDiseased && sawHealthy); i++) {
    const r = await detector.predict({ image: Buffer.from(`img-${i}`) });
    if (r.status === "diseased") {
      sawDiseased = true;
      assert.ok(r.treatment, "diseased should include a treatment");
      assert.ok(r.treatment.medicineName.length > 0);
      assert.match(r.treatment.imageUrl, /\/medicine-image\/.+\.png/);
    } else if (r.status === "healthy") {
      sawHealthy = true;
      assert.equal(r.treatment, null);
      assert.ok(r.suggestions.length > 0);
    }
  }
  assert.ok(sawDiseased, "expected at least one diseased result across probes");
  assert.ok(sawHealthy, "expected at least one healthy result across probes");
});

test("crop hint biases prediction to that crop or healthy", async () => {
  const detector = new MockDiseaseDetector();
  const result = await detector.predict({
    image: Buffer.from("wheat-leaf"),
    cropHint: "wheat",
  });
  assert.ok(result.crop === "wheat" || result.crop === null);
});
