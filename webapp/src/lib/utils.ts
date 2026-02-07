// Shared utility functions for bird classifier

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Apply softmax to convert logits to probabilities
 */
export function softmax(logits: number[]): number[] {
  if (logits.length === 0) return [];
  const maxLogit = Math.max(...logits);
  const exps = logits.map(x => Math.exp(x - maxLogit));
  const sumExps = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sumExps);
}

/**
 * Get top K predictions from probability array
 */
export function getTopK(probs: number[], k: number): Array<{ index: number; confidence: number }> {
  return probs
    .map((prob, index) => ({ index, confidence: prob }))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, k);
}

/**
 * Validate bounding box values for security and correctness
 */
export function validateBoundingBox(bbox: unknown): BoundingBox | undefined {
  if (!bbox || typeof bbox !== 'object') return undefined;

  const b = bbox as Record<string, unknown>;
  const x = Number(b.x);
  const y = Number(b.y);
  const width = Number(b.width);
  const height = Number(b.height);

  // All values must be finite non-negative numbers
  if (!Number.isFinite(x) || !Number.isFinite(y) ||
      !Number.isFinite(width) || !Number.isFinite(height)) {
    return undefined;
  }

  if (x < 0 || y < 0 || width <= 0 || height <= 0) {
    return undefined;
  }

  // Sanity check: values shouldn't be absurdly large
  if (x > 100000 || y > 100000 || width > 100000 || height > 100000) {
    return undefined;
  }

  return { x: Math.round(x), y: Math.round(y), width: Math.round(width), height: Math.round(height) };
}

/**
 * Sanitize bird name to prevent prompt injection
 */
export function sanitizeBirdName(name: string): string {
  // Only allow alphanumeric, spaces, hyphens, and apostrophes
  return name
    .replace(/[^a-zA-Z0-9\s\-']/g, '')
    .slice(0, 100)
    .trim();
}

/**
 * Convert NABirds class name to Audubon slug
 * e.g., "0001_Black_footed_Albatross" -> "black-footed-albatross"
 */
export function toAudubonSlug(className: string): string {
  return className
    .replace(/^\d+_/, '') // Remove leading numbers
    .replace(/_/g, '-')   // Replace underscores with hyphens
    .toLowerCase();
}

/**
 * Format class name for display
 * e.g., "0799_American_Goldfinch" -> "American Goldfinch"
 */
export function formatClassName(name: string): string {
  return name.replace(/^\d+_/, '').replace(/_/g, ' ');
}
