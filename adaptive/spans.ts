import type { shakeCompactFooter } from "@oh-my-pi/pi-utils/shake-text";

export type CompactFooter = typeof shakeCompactFooter;

const MARKER = /^… \[([1-9]\d*) (line|lines) omitted\]$/;
const FOOTER =
	/^\[… (0|[1-9]\d*) (line|lines) compacted \(~(0|[1-9]\d*) tokens\)(?: — recover: (\S+) \(region ([1-9]\d*)\))?\]$/;
// Upper bound on forward/backward state cells (digest length x original length); denser mappings
// return an empty guaranteed kept set rather than growing time or memory without bound.
const MAX_MAPPING_CELLS = 16_000_000;

function gapMarkerLine(count: number): string {
	return `… [${count} ${count === 1 ? "line" : "lines"} omitted]`;
}

/** Omitted-line count for a canonical gap marker produced by OMP compaction, or undefined. */
function markerCount(line: string): number | undefined {
	const match = MARKER.exec(line);
	if (!match) return undefined;
	const rawCount = match[1];
	const unit = match[2];
	if (rawCount === undefined || unit === undefined) return undefined;
	const count = Number(rawCount);
	if (!Number.isSafeInteger(count) || count < 1) return undefined;
	if ((count === 1) !== (unit === "line")) return undefined;
	return count;
}

/**
 * Render a subset of `lines` (original indices, strictly increasing) with OMP gap markers and an
 * injected compact footer. Unchanged full selections return the joint original text unchanged.
 */
export function render(
	lines: readonly string[],
	indices: readonly number[],
	originalTokens: number,
	footer: CompactFooter,
	regionNumber = 1,
	artifactId: string | undefined = undefined,
): string {
	if (!Array.isArray(lines) || !Array.isArray(indices)) throw new TypeError("lines and indices must be arrays");
	if (typeof footer !== "function") throw new TypeError("footer must be a function");
	let previous = -1;
	for (const index of indices) {
		if (!Number.isSafeInteger(index) || index < 0 || index >= lines.length) {
			throw new RangeError("line index out of range");
		}
		if (index <= previous) throw new RangeError("indices must be strictly increasing");
		previous = index;
	}
	if (indices.length === lines.length) return lines.join("\n");
	if (!Number.isSafeInteger(originalTokens) || originalTokens < 0) {
		throw new RangeError("originalTokens must be a non-negative safe integer");
	}
	if (!Number.isSafeInteger(regionNumber) || regionNumber < 1) {
		throw new RangeError("regionNumber must be a positive safe integer");
	}

	const out: string[] = [];
	let next = 0;
	for (const index of indices) {
		const line = lines[index];
		if (line === undefined) throw new RangeError("line index out of range");
		if (index > next) out.push(gapMarkerLine(index - next));
		out.push(line);
		next = index + 1;
	}
	if (next < lines.length) out.push(gapMarkerLine(lines.length - next));
	out.push(footer(lines.length - indices.length, originalTokens, regionNumber, artifactId));
	return out.join("\n");
}

/**
 * Original line indices that appear whole in every valid reading of an OMP compact digest.
 *
 * Positions come from gap-marker counts and exact or `…`-truncated line boundaries, never from
 * searching arbitrary matched text. An original line that itself reads like a gap marker permits
 * several readings; an index is returned only when no complete compact path skips it, so
 * ambiguity never receives credit. Iterative forward/backward DAG reachability gives exact
 * intersections in O(digest line count x original line count) time without enumerating readings.
 */
export function digestLines(original: readonly string[], digest: string): number[] {
	if (!Array.isArray(original)) throw new TypeError("original must be an array");
	if (typeof digest !== "string") throw new TypeError("digest must be a string");

	const body = digest.split("\n");
	const footerLine = body.pop() ?? "";
	const match = FOOTER.exec(footerLine);
	if (!match) throw new Error("digest has no footer");
	const rawOmitted = match[1];
	const unit = match[2];
	const rawTokens = match[3];
	if (rawOmitted === undefined || unit === undefined || rawTokens === undefined) {
		throw new Error("digest has a malformed footer");
	}
	const omitted = Number(rawOmitted);
	const tokens = Number(rawTokens);
	if (!Number.isSafeInteger(omitted) || !Number.isSafeInteger(tokens)) {
		throw new Error("digest has a malformed footer");
	}
	if ((omitted === 1) !== (unit === "line")) throw new Error("digest has a malformed footer");
	if (match[4] !== undefined) {
		const rawRegion = match[5];
		if (rawRegion === undefined || !Number.isSafeInteger(Number(rawRegion))) {
			throw new Error("digest has a malformed footer");
		}
	}

	const n = original.length;
	const m = body.length;
	if (m > MAX_MAPPING_CELLS || n > MAX_MAPPING_CELLS || (m + 1) * (n + 1) > MAX_MAPPING_CELLS) {
		return [];
	}

	const stride = n + 1;
	// back[(o * stride) + i] === 1 iff original line position i can still be reached from state (o, i)
	// along a path that finishes at (body line m, original line n).
	const back = new Uint8Array(stride * (m + 1));
	back[m * stride + n] = 1;

	for (let o = m - 1; o >= 0; o--) {
		const base = o * stride;
		const nextBase = (o + 1) * stride;
		const line = body[o] ?? "";
		const gap = markerCount(line);
		const prefix = line.endsWith("…") ? line.slice(0, -1) : null;
		for (let i = 0; i <= n; i++) {
			let ok = false;
			if (gap !== undefined && i <= n - gap && back[nextBase + i + gap]) {
				ok = true;
			}
			if (!ok && i < n) {
				const orig = original[i];
				if (orig !== undefined) {
					const matched = line === orig || (prefix !== null && orig.startsWith(prefix));
					if (matched && back[nextBase + i + 1]) ok = true;
				}
			}
			if (ok) back[base + i] = 1;
		}
	}

	if (!back[0]) throw new Error("digest does not map onto the original lines");

	// Difference array over skipped original positions; each non-keep edge from a complete-path
	// state marks [i, j-1] of source indices it omits rather than keeps.
	const skips = new Float64Array(n + 2);
	let fwd = new Uint8Array(stride);
	let nextFwd = new Uint8Array(stride);
	fwd[0] = 1;

	for (let o = 0; o < m; o++) {
		nextFwd.fill(0);
		const base = o * stride;
		const nextBase = (o + 1) * stride;
		const line = body[o] ?? "";
		const gap = markerCount(line);
		const prefix = line.endsWith("…") ? line.slice(0, -1) : null;
		for (let i = 0; i <= n; i++) {
			if (!fwd[i] || !back[base + i]) continue;
			if (gap !== undefined && i <= n - gap) {
				const j = i + gap;
				nextFwd[j] = 1;
				if (back[nextBase + j]) {
					skips[i] += 1;
					skips[j] -= 1;
				}
			}
			if (i < n) {
				const orig = original[i];
				if (orig !== undefined) {
					if (line === orig) {
						nextFwd[i + 1] = 1;
					} else if (prefix !== null && orig.startsWith(prefix)) {
						nextFwd[i + 1] = 1;
						if (back[nextBase + i + 1]) {
							skips[i] += 1;
							skips[i + 1] -= 1;
						}
					}
				}
			}
		}
		const swap = fwd;
		fwd = nextFwd;
		nextFwd = swap;
	}

	const kept: number[] = [];
	let cover = 0;
	for (let k = 0; k < n; k++) {
		cover += skips[k] ?? 0;
		if (cover === 0) kept.push(k);
	}
	return kept;
}
