import type { Components } from "./api";

const AXIS: Record<string, string> = {
  flat: "Flat", cork: "Cork", bio: "Bio", rodeo: "Rodeo", misty: "Misty",
  backflip: "Backflip", frontflip: "Frontflip",
};
const MULT: Record<number, string> = { 2: "Double ", 3: "Triple " };

export const titleCase = (s: string) => s.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());

export function axisLabel(c: Components) {
  return c.axis === "flat" ? "Flat" : `${MULT[c.inversions] ?? ""}${AXIS[c.axis] ?? c.axis}`;
}
