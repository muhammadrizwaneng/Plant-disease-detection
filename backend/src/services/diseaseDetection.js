import { createHash, randomUUID } from "node:crypto";
import { config } from "../config.js";
import { DISEASE_KB, SAFETY_NOTE } from "./diseaseKnowledgeBase.js";

/**
 * @typedef {import("../types.js").DiagnosisResult} DiagnosisResult
 *
 * @typedef {Object} PredictInput
 * @property {Buffer} image       Raw image bytes uploaded by the farmer.
 * @property {string} [cropHint]  Optional crop hint, e.g. "wheat".
 */

/**
 * The seam that makes ML swappable. Both detectors return the same
 * DiagnosisResult shape, so the API and clients never change:
 * - RemoteMlDetector (ML_PROVIDER=remote): real MobileNetV2 inference via the
 *   Python ml-service. This is the production path.
 * - MockDiseaseDetector (ML_PROVIDER=mock): a fast, dependency-free dev stand-in
 *   over a wheat/rice/cotton knowledge base. Not a real model.
 */

function slugify(name) {
  return name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
}

/**
 * Fast dev stand-in (NOT a real model). Deterministically hashes the image bytes
 * to pick a class, then returns the enriched DiagnosisResult shape — including a
 * treatment whose picture is served by the ml-service's medicine-image endpoint.
 */
export class MockDiseaseDetector {
  provider = "mock";

  /**
   * @param {PredictInput} input
   * @returns {Promise<DiagnosisResult>}
   */
  async predict({ image, cropHint }) {
    const candidates = cropHint
      ? DISEASE_KB.filter(
          (d) => d.crop === cropHint.toLowerCase() || d.key === "healthy",
        )
      : DISEASE_KB;
    const pool = candidates.length > 0 ? candidates : DISEASE_KB;

    const hash = createHash("sha256").update(image).digest();
    const pick = pool[hash[0] % pool.length];
    const confidence = Number((0.78 + (hash[1] / 255) * 0.21).toFixed(4));

    let treatment = null;
    if (pick.treatment) {
      const slug = slugify(pick.treatment.medicineName);
      const name = encodeURIComponent(pick.treatment.medicineName);
      treatment = {
        ...pick.treatment,
        imageUrl: `${config.mlServiceUrl}/medicine-image/${slug}.png?name=${name}`,
      };
    }

    return {
      id: randomUUID(),
      label: pick.key,
      status: pick.status,
      disease: pick.disease,
      confidence,
      crop: pick.crop ?? cropHint?.toLowerCase() ?? null,
      condition: pick.status === "healthy" ? "Healthy" : pick.disease,
      severity: pick.severity,
      advice: pick.advice,
      suggestions: pick.suggestions,
      treatment,
      top3: [{ label: pick.key, confidence }],
      modelTrained: false,
      safetyNote: SAFETY_NOTE,
      provider: this.provider,
      createdAt: new Date().toISOString(),
    };
  }
}

/**
 * Real detection: POSTs the image to the Python ml-service (MobileNetV2/TFLite)
 * and maps its response onto DiagnosisResult. Used when ML_PROVIDER=remote.
 */
export class RemoteMlDetector {
  provider = "remote";

  /** @param {string} baseUrl */
  constructor(baseUrl) {
    this.baseUrl = baseUrl;
  }

  /**
   * @param {PredictInput} input
   * @returns {Promise<DiagnosisResult>}
   */
  async predict({ image, cropHint }) {
    const form = new FormData();
    form.append("image", new Blob([image]), "upload.jpg");
    if (cropHint) form.append("crop", cropHint);

    const res = await fetch(`${this.baseUrl}/predict`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => "");
      throw new Error(`ml-service responded ${res.status}: ${detail}`);
    }
    const data = await res.json();

    const treatment = data.treatment
      ? {
          medicineName: data.treatment.medicineName,
          activeIngredient: data.treatment.activeIngredient,
          dosage: data.treatment.dosage,
          imageUrl: data.treatment.imageUrl,
        }
      : null;

    return {
      id: randomUUID(),
      label: data.label ?? null,
      status: data.status ?? "uncertain",
      disease: data.disease,
      confidence: data.confidence,
      crop: data.crop ?? cropHint?.toLowerCase() ?? null,
      condition: data.condition ?? null,
      severity: data.severity ?? "moderate",
      advice: data.advice ?? [],
      suggestions: data.suggestions ?? [],
      treatment,
      top3: data.top3 ?? [],
      modelTrained: Boolean(data.modelTrained),
      safetyNote: data.safetyNote ?? SAFETY_NOTE,
      provider: this.provider,
      createdAt: new Date().toISOString(),
    };
  }
}

/**
 * Tries the real ML model first; falls back to the mock KB when:
 * (a) the remote service is unreachable, or
 * (b) the model is not yet trained for the requested Pakistan crop
 *     (wheat / rice / cotton).
 * Once the Colab notebook has been run and the trained model is installed,
 * all crops go through real inference automatically.
 */
const PAKISTAN_CROPS = new Set(["wheat", "rice", "cotton"]);

export class HybridDetector {
  provider = "hybrid";

  /** @param {RemoteMlDetector} remote @param {MockDiseaseDetector} mock */
  constructor(remote, mock) {
    this.remote = remote;
    this.mock = mock;
  }

  /**
   * @param {PredictInput} input
   * @returns {Promise<DiagnosisResult>}
   */
  async predict({ image, cropHint }) {
    const isPakistanCrop =
      cropHint && PAKISTAN_CROPS.has(cropHint.toLowerCase());

    try {
      const result = await this.remote.predict({ image, cropHint });

      // Model not trained at all → always fall back
      if (!result.modelTrained) {
        const fallback = await this.mock.predict({ image, cropHint });
        return { ...fallback, provider: "hybrid" };
      }

      // Model is trained but returned a label from a different crop family →
      // the model doesn't know this crop yet (e.g., PlantVillage has no wheat/rice/cotton).
      // Fall back to the mock KB which has real agronomic advice for Pakistan crops.
      if (isPakistanCrop) {
        const labelCrop = (result.label ?? "").split("___")[0].toLowerCase();
        if (labelCrop !== cropHint.toLowerCase()) {
          const fallback = await this.mock.predict({ image, cropHint });
          return { ...fallback, provider: "hybrid" };
        }
      }

      return result;
    } catch {
      return this.mock.predict({ image, cropHint });
    }
  }
}

/**
 * Builds the detector selected by configuration.
 * @returns {MockDiseaseDetector | RemoteMlDetector | HybridDetector}
 */
export function createDetector() {
  if (config.mlProvider === "remote") {
    return new RemoteMlDetector(config.mlServiceUrl);
  }
  if (config.mlProvider === "hybrid") {
    return new HybridDetector(
      new RemoteMlDetector(config.mlServiceUrl),
      new MockDiseaseDetector(),
    );
  }
  return new MockDiseaseDetector();
}
