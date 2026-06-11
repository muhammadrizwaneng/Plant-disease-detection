import express from "express";
import cors from "cors";
import { config } from "./config.js";
import { healthRouter } from "./routes/health.js";
import { diagnosisRouter } from "./routes/diagnosis.js";
import { marketplaceRouter } from "./routes/marketplace.js";

export function createApp() {
  const app = express();

  app.use(
    cors({
      origin: config.corsOrigin === "*" ? true : config.corsOrigin.split(","),
    }),
  );
  app.use(express.json());

  app.use("/api/health", healthRouter);
  app.use("/api/diagnosis", diagnosisRouter);
  app.use("/api/marketplace", marketplaceRouter);

  // 404 fallback
  app.use((_req, res) => {
    res.status(404).json({ error: "Not found" });
  });

  // Centralized error handler (Express identifies it by its 4 arguments)
  app.use((err, _req, res, _next) => {
    console.error("[error]", err);
    const status = typeof err?.status === "number" ? err.status : 500;
    res.status(status).json({ error: err?.message ?? "Internal server error" });
  });

  return app;
}
