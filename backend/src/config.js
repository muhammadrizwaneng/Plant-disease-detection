/** Centralized runtime configuration. */

/** @typedef {"mock" | "remote" | "hybrid"} MlProvider */

/**
 * @param {string | undefined} value
 * @returns {MlProvider}
 */
function parseProvider(value) {
  if (value === "remote") return "remote";
  if (value === "hybrid") return "hybrid";
  return "mock";
}

export const config = {
  port: Number(process.env.PORT ?? 4000),
  mlProvider: parseProvider(process.env.ML_PROVIDER),
  mlServiceUrl: process.env.ML_SERVICE_URL ?? "http://localhost:8000",
  corsOrigin: process.env.CORS_ORIGIN ?? "*",
};
