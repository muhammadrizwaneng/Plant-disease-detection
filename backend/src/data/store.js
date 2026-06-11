import { randomUUID } from "node:crypto";

/**
 * In-memory marketplace store for the MVP. Behind a small repository-style class
 * so swapping to PostgreSQL later is contained to this file.
 *
 * @typedef {import("../types.js").Listing} Listing
 */
class ListingStore {
  /** @type {Listing[]} */
  #listings = [];

  /** @param {Array<Omit<Listing, "id" | "createdAt">>} seed */
  constructor(seed = []) {
    for (const item of seed) this.create(item);
  }

  /** @returns {Listing[]} newest first */
  list() {
    return [...this.#listings].sort((a, b) =>
      b.createdAt.localeCompare(a.createdAt),
    );
  }

  /**
   * @param {Omit<Listing, "id" | "createdAt">} input
   * @returns {Listing}
   */
  create(input) {
    /** @type {Listing} */
    const listing = {
      ...input,
      id: randomUUID(),
      createdAt: new Date().toISOString(),
    };
    this.#listings.push(listing);
    return listing;
  }
}

export const listingStore = new ListingStore([
  {
    type: "produce",
    title: "Fresh wheat — Grade A",
    crop: "wheat",
    quantity: "500 kg",
    pricePkr: 32000,
    location: "Kasur, Punjab",
    contact: "+92 300 1234567",
  },
  {
    type: "produce",
    title: "Basmati rice (paddy)",
    crop: "rice",
    quantity: "1200 kg",
    pricePkr: 90000,
    location: "Sheikhupura, Punjab",
    contact: "+92 321 7654321",
  },
  {
    type: "input",
    title: "Urea fertilizer (50 kg bags)",
    crop: "any",
    quantity: "40 bags",
    pricePkr: 4500,
    location: "Lahore, Punjab",
    contact: "+92 333 2223344",
  },
]);
