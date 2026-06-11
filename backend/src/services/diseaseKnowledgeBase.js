/**
 * Knowledge base for the Node mock detector. Covers crops common in Pakistan
 * (wheat, rice, cotton) — which deliberately complements the PlantVillage model
 * behind the Python ml-service (that dataset has no wheat/rice/cotton). Each
 * entry carries enough to build the same enriched DiagnosisResult the real
 * model returns: status, advice/suggestions, and a treatment (medicine).
 *
 * @typedef {import("../types.js").Severity} Severity
 *
 * @typedef {Object} KbTreatment
 * @property {string} medicineName
 * @property {string} activeIngredient
 * @property {string} dosage
 *
 * @typedef {Object} DiseaseInfo
 * @property {string} key
 * @property {"healthy" | "diseased"} status
 * @property {string} disease
 * @property {string | null} crop
 * @property {Severity} severity
 * @property {string[]} advice
 * @property {string[]} suggestions
 * @property {KbTreatment | null} treatment
 */

/** @type {DiseaseInfo[]} */
export const DISEASE_KB = [
  {
    key: "healthy",
    status: "healthy",
    disease: "Healthy — no disease detected",
    crop: null,
    severity: "low",
    advice: ["No treatment needed."],
    suggestions: [
      "Leaf appears healthy. Maintain current irrigation and nutrition schedule.",
      "Keep scouting weekly; photograph any new spots or discoloration early.",
      "Use certified seed and rotate crops to keep disease pressure low.",
    ],
    treatment: null,
  },
  {
    key: "wheat_leaf_rust",
    status: "diseased",
    disease: "Wheat Leaf Rust (Puccinia triticina)",
    crop: "wheat",
    severity: "high",
    advice: [
      "Apply fungicide at first sign; remove volunteer wheat between seasons.",
      "Prefer rust-resistant wheat varieties in the next sowing season.",
    ],
    suggestions: [],
    treatment: {
      medicineName: "Tilt (Propiconazole)",
      activeIngredient: "Propiconazole",
      dosage: "1 ml/L water, repeat after 15 days",
    },
  },
  {
    key: "wheat_powdery_mildew",
    status: "diseased",
    disease: "Wheat Powdery Mildew (Blumeria graminis)",
    crop: "wheat",
    severity: "moderate",
    advice: [
      "Avoid excess nitrogen; improve airflow by avoiding over-dense sowing.",
      "Spray at first signs and repeat if it spreads.",
    ],
    suggestions: [],
    treatment: {
      medicineName: "Sulphur 80 WP",
      activeIngredient: "Sulphur",
      dosage: "2–3 g/L water, 7–10 day intervals",
    },
  },
  {
    key: "rice_blast",
    status: "diseased",
    disease: "Rice Blast (Magnaporthe oryzae)",
    crop: "rice",
    severity: "high",
    advice: [
      "Drain the field intermittently; avoid late or excessive nitrogen.",
      "Use blast-resistant varieties next season.",
    ],
    suggestions: [],
    treatment: {
      medicineName: "Beam 75 WP (Tricyclazole)",
      activeIngredient: "Tricyclazole",
      dosage: "0.6 g/L water, at boot and heading stages",
    },
  },
  {
    key: "rice_bacterial_blight",
    status: "diseased",
    disease: "Rice Bacterial Leaf Blight (Xanthomonas oryzae)",
    crop: "rice",
    severity: "moderate",
    advice: [
      "Use certified seed and balanced fertilization; drain fields where possible.",
      "Avoid clipping leaf tips during transplanting.",
    ],
    suggestions: [],
    treatment: {
      medicineName: "Copper Oxychloride 50 WP",
      activeIngredient: "Copper oxychloride",
      dosage: "3 g/L water, repeat after 10 days",
    },
  },
  {
    key: "cotton_leaf_curl",
    status: "diseased",
    disease: "Cotton Leaf Curl Virus (CLCuV)",
    crop: "cotton",
    severity: "high",
    advice: [
      "No cure for the virus — control whitefly vectors early and rogue out infected plants.",
      "Sow CLCuV-tolerant cotton varieties and avoid late sowing.",
    ],
    suggestions: [],
    treatment: {
      medicineName: "Confidor (Imidacloprid) — for whitefly vector",
      activeIngredient: "Imidacloprid",
      dosage: "0.3–0.5 ml/L water, as labeled",
    },
  },
  {
    key: "cotton_bacterial_blight",
    status: "diseased",
    disease: "Cotton Bacterial Blight (Xanthomonas citri pv. malvacearum)",
    crop: "cotton",
    severity: "moderate",
    advice: [
      "Treat seed before sowing; avoid overhead irrigation that splashes bacteria.",
      "Remove and burn infected crop residue after harvest.",
    ],
    suggestions: [],
    treatment: {
      medicineName: "Copper Oxychloride 50 WP",
      activeIngredient: "Copper oxychloride",
      dosage: "3 g/L water, 7–10 day intervals",
    },
  },
];

export const SAFETY_NOTE =
  "General guidance only. Read and follow the product label, observe local " +
  "regulations and pre-harvest intervals, and consult a local agronomist " +
  "before applying any chemical.";
