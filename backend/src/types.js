/**
 * Shared domain typedefs (JSDoc only) for the AgriTech API. Pure documentation:
 * it gives editor IntelliSense and mirrors the data model in docs/ARCHITECTURE.md
 * without introducing TypeScript. Reference from other files with, e.g.:
 *   @typedef {import("../types.js").DiagnosisResult} DiagnosisResult
 *
 * @typedef {"low" | "moderate" | "high"} Severity
 * @typedef {"healthy" | "diseased" | "uncertain"} DiagnosisStatus
 *
 * @typedef {Object} Treatment
 * @property {string} medicineName
 * @property {string} activeIngredient
 * @property {string} dosage
 * @property {string} imageUrl        picture of the recommended product
 *
 * @typedef {Object} TopPrediction
 * @property {string} label
 * @property {number} confidence
 *
 * @typedef {Object} DiagnosisResult
 * @property {string} id
 * @property {string | null} label         raw model class label (remote only)
 * @property {DiagnosisStatus} status
 * @property {string} disease
 * @property {number} confidence            0..1
 * @property {string | null} crop
 * @property {string | null} condition
 * @property {Severity} severity
 * @property {string[]} advice              management steps (diseased)
 * @property {string[]} suggestions         crop-improvement tips (healthy/uncertain)
 * @property {Treatment | null} treatment   medicine + picture (null if healthy/uncertain)
 * @property {TopPrediction[]} top3         top-3 model classes (remote only)
 * @property {boolean} modelTrained         false while running an untrained placeholder
 * @property {string} safetyNote
 * @property {"mock" | "remote"} provider
 * @property {string} createdAt             ISO timestamp
 *
 * @typedef {"produce" | "input"} ListingType
 *
 * @typedef {Object} Listing
 * @property {string} id
 * @property {ListingType} type
 * @property {string} title
 * @property {string} crop
 * @property {string} quantity
 * @property {number} pricePkr
 * @property {string} location
 * @property {string} contact
 * @property {string} createdAt    ISO timestamp
 */

export {};
