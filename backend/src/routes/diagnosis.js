import { Router } from "express";
import multer from "multer";
import { createDetector } from "../services/diseaseDetection.js";

export const diagnosisRouter = Router();

const detector = createDetector();

// Keep uploads in memory (MVP); cap size to 8 MB. Swap to disk/object storage later.
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 8 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    cb(null, file.mimetype.startsWith("image/"));
  },
});

/**
 * POST /api/diagnosis
 * multipart/form-data:
 *   - image: the crop/leaf photo (required)
 *   - crop:  optional hint, e.g. "wheat"
 */
diagnosisRouter.post("/", upload.single("image"), async (req, res, next) => {
  try {
    if (!req.file) {
      return res
        .status(400)
        .json({ error: "An image file is required (field name: 'image')." });
    }
    const cropHint =
      typeof req.body?.crop === "string" ? req.body.crop : undefined;

    const result = await detector.predict({
      image: req.file.buffer,
      cropHint,
    });
    res.json(result);
  } catch (err) {
    next(err);
  }
});
