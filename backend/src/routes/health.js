import { Router } from "express";
import { config } from "../config.js";

export const healthRouter = Router();

healthRouter.get("/", (_req, res) => {
  res.json({
    status: "ok",
    service: "agritech-backend",
    mlProvider: config.mlProvider,
    time: new Date().toISOString(),
  });
});
