import { Router } from "express";
import { z } from "zod";
import { listingStore } from "../data/store.js";

export const marketplaceRouter = Router();

const createListingSchema = z.object({
  type: z.enum(["produce", "input"]),
  title: z.string().min(2).max(120),
  crop: z.string().min(1).max(40),
  quantity: z.string().min(1).max(40),
  pricePkr: z.number().positive(),
  location: z.string().min(2).max(120),
  contact: z.string().min(5).max(40),
});

/** GET /api/marketplace/listings — browse all listings (newest first). */
marketplaceRouter.get("/listings", (_req, res) => {
  res.json({ listings: listingStore.list() });
});

/** POST /api/marketplace/listings — create a listing. */
marketplaceRouter.post("/listings", (req, res) => {
  const parsed = createListingSchema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({
      error: "Invalid listing payload.",
      details: parsed.error.flatten(),
    });
  }
  const listing = listingStore.create(parsed.data);
  res.status(201).json(listing);
});
