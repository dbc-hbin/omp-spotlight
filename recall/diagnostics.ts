import { diagnosticScores } from "./log-head";
import type { RankRequest } from "./native";
import { recoverLog } from "./recover-log";

// Only complete, successful progress records are expendable. A warning, annotation
// or extra field after one changes its meaning and must survive verbatim.
const progress = [
	/^\S+::\S+ PASSED(?:\s+\[\s*\d{1,3}%\])?$/,
	/^test [\w.:/-]+ \.\.\. ok$/,
	/^(?:Compiling|Checking) [\w.-]+ v\d+\.\d+\.\d+[\w.+-]*$/,
	/^(?:Downloading|Using cached) [\w.+-]+\.(?:whl|tar\.gz|zip) \(\d+(?:\.\d+)? [kMGT]?B\)$/,
	/^(?:GET|HEAD|POST|PUT|PATCH|DELETE) \/[^\s?]* 2\d\d \d+(?:\.\d+)?m?s$/,
	/^[\dT:.+Z-]+ INFO [\w.-]+: (?:finished|completed) in \d+(?:\.\d+)?m?s, 0 errors?$/,
] as const;

const failure = /\b(?:fail(?:ed|ures?)?|fatal|panic(?:ked)?|traceback|err(?:or)?|exception|assertion|caused by|timed out|denied|forbidden|unauthorized|refused|not found|does not exist|already in use|out of memory|exceeded|sqlstate)\b/i;
const diagnostic = /^(?:E\s+|>\s+assert\b|[×✗✕]|not ok\b)|\b(?:\w+(?:Error|Exception)|[A-Z]{1,4}\d{3,})(?=:|$)/;
const summary = /\b(?:exit(?:ed)?(?: with)? (?:status|code)|\d+ (?:passed|failed|skipped|errors?|warnings?)|short test summary|test suites?)\b|^(?:expected|received|actual):/i;

export type LogScorer = (input: RankRequest) => Promise<readonly number[] | undefined>;

interface LogSelection {
	readonly keep: ReadonlySet<number>;
	readonly additions?: readonly number[];
}

export interface LogPolicy {
	readonly query: () => string;
	readonly score: LogScorer;
	readonly window: boolean;
	readonly heat: string;
	readonly fits: (keep: ReadonlySet<number>) => boolean;
	readonly fitsDense: (keep: ReadonlySet<number>) => boolean;
}

// Verbose runners can hide a rare assertion between hundreds of T.Log-style
// progress records. Compare whole templates, including the emitting file and line.
function progressRun(lines: readonly string[]) {
	const forms = new Map<string, number[]>();
	for (const [i, raw] of lines.entries()) {
		if (raw.length > 512 || !/^\s*\S+\.\w+:\d+:\s/.test(raw) ||
			!/\b(?:checking|running|processing|testing|validating)\b/i.test(raw) ||
			/\b(?:error|fail\w*|fatal|warning|expected|got|want|assert\w*|mismatch)\b|:\/\/|[\x00-\x08\x0b-\x1f]/i.test(raw)) continue;
		const form = raw.replace(/:\s+(.+)$/, (_, text: string) => `: ${text.replace(/\d+/g, "#")}`);
		const group = forms.get(form) ?? [];
		group.push(i);
		forms.set(form, group);
	}
	for (const group of forms.values()) {
		if (group.length >= 32 && group.length >= 0.8 * lines.length) return new Set(group);
	}
}

/** Return the rule selection immediately if it recovered an intact diagnostic. */
export async function testEvidence(lines: readonly string[], visible: ReadonlySet<number>,
	policy: LogPolicy): Promise<LogSelection | undefined> {
	if (policy.window) return recoverLog(lines, visible, policy);
	const kinds = new Uint8Array(lines.length);
	const barrier = progress.length + 1;
	const counts = new Uint32Array(barrier + 1);
	const anchors: number[] = [];
	for (const [i, raw] of lines.entries()) {
		const line = raw.length <= 1024 ? raw.replace(/\x1b\[[\d;]*m/g, "").trim() : "";
		// Never introduce an address, terminal command or synthetic tool notice from a gap.
		if (raw.length > 1024 || /:\/\/|[\x00-\x08\x0b-\x1f\x7f-\x9f]|^\[exit code\b/.test(line)) {
			kinds[i] = barrier;
			continue;
		}
		// Warnings stay visible, but incidental mentions of failure in one aren't anchors.
		if (/^(?:warn(?:ing)?[: ]|\[warn(?:ing)?\])/i.test(line)) continue;
		const kind = progress.findIndex(pattern => pattern.test(line)) + 1;
		kinds[i] = kind;
		if (kind) {
			if (visible.has(i)) counts[kind]++;
		} else if (failure.test(line) || diagnostic.test(line) || summary.test(line)) {
			anchors.push(i);
		}
	}

	// Keep the assertion's setup, source excerpt, stack frames and continuation
	// together. Stop at the next progress record, not a file or language boundary.
	const rescue = new Set<number>();
	let chars = 0;
	rescuing: for (const i of anchors) {
		let start = i;
		let end = i;
		while (start > i - 2 && kinds[start - 1] === 0) start--;
		while (end < i + 4 && kinds[end + 1] === 0) end++;
		for (let j = start; j <= end; j++) {
			if (visible.has(j) || rescue.has(j)) continue;
			rescue.add(j);
			chars += lines[j].length + 1;
			if (rescue.size > 64 || chars > 8192) break rescuing;
		}
	}
	const keep = new Set<number>();
	const routine = new Set<number>();
	for (const [i, kind] of kinds.entries()) {
		if (rescue.has(i) || (visible.has(i) && counts[kind] < 3)) keep.add(i);
		else if (visible.has(i)) routine.add(i);
	}
	if (rescue.size && rescue.size <= 64 && chars <= 8192 && policy.fits(keep)) return { keep };
	// Simple failures and short outputs do not justify waking the local backbone.
	const repeated = progressRun(lines);
	if (repeated) {
		for (const i of repeated) if (visible.has(i)) routine.add(i);
	}
	if (!repeated && routine.size < 12) return recoverLog(lines, visible, policy);

	const distance = new Uint8Array(lines.length).fill(7);
	for (const anchor of anchors) {
		for (let j = Math.max(0, anchor - 6); j <= Math.min(lines.length - 1, anchor + 6); j++) {
			distance[j] = Math.min(distance[j], Math.abs(j - anchor));
		}
	}
	const pool = lines.flatMap((line, i) =>
		kinds[i] !== barrier && line.length <= 512 && line.trim() && (!kinds[i] || routine.has(i)) ? [i] : []);
	// Reserve space for divergent lines and anything whose removal needs a score.
	for (const i of pool) {
		if (routine.has(i) || (repeated && !repeated.has(i))) distance[i] = 0;
	}
	const indices: number[] = [];
	let length = 0;
	for (const i of pool.sort((a, b) => distance[a] - distance[b] || b - a)) {
		if (indices.length >= 48) break;
		if (length + lines[i].length > 5000) continue;
		indices.push(i);
		length += lines[i].length;
	}
	if (!indices.some(i => routine.has(i))) return;
	const query = policy.query().trim().slice(0, 700);
	if (!query || /\b(?:passed|successful|progress|all tests)\b|성공한|통과한|진행률/i.test(query)) return;
	const batch = indices.sort((a, b) => a - b).map(i => lines[i]);
	const prior = await policy.score({ domain: "code", lines: batch, query });
	if (!prior) return;
	const scores = diagnosticScores(batch, query, prior);
	// Only scored, repetitive progress is expendable. Neither a low model
	// probability nor a high token cost can remove a visible diagnostic.
	const protectedLines = new Set(visible);
	for (const [j, i] of indices.entries()) {
		if (routine.has(i) && scores[j] < 0.2) protectedLines.delete(i);
	}
	// Use the dev F1 threshold for exceptions to a dominant template. Else
	// use the higher precision threshold to avoid adding unrelated context.
	const threshold = repeated ? 0.3 : 0.55;
	const additions = indices.map((i, j) => ({ i, score: scores[j] }))
		.filter(c => !visible.has(c.i) && !repeated?.has(c.i) && c.score >= threshold)
		.sort((a, b) => b.score - a.score).slice(0, 4).map(c => c.i);
	if (protectedLines.size === visible.size && !additions.length) return;
	return { keep: protectedLines, additions };
}
