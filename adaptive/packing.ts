import type {
	ProgressiveShakeItem,
	ShakeRegion,
	SessionMessageEntry,
	Tokenizer,
} from "@oh-my-pi/pi-agent-core";
import { render } from "./spans";
import type { CompactFooter } from "./spans";

export interface Packing {
	readonly cap: number;
	readonly priorities: readonly (readonly number[])[];
}

export interface PackingInput extends Packing {
	readonly footer: CompactFooter;
	readonly artifactId?: string | undefined;
}

export interface PackingPlan {
	readonly cost: number;
	readonly items: ProgressiveShakeItem[];
}

type ToolRegion = Extract<ShakeRegion, { kind: "toolResult" }>;
type ToolResultMessage = Extract<SessionMessageEntry["message"], { role: "toolResult" }>;

interface Doc {
	readonly lines: readonly string[];
	readonly region: ToolRegion;
	readonly message: ToolResultMessage;
	/** Full-message token cost of the untouched result under the caller's tokenizer. */
	readonly full: number;
	readonly scores: readonly number[];
	readonly rank: number[];
}

/**
 * Pack non-error tool results toward `cap` by keeping the highest-priority source lines of each
 * region and replacing omitted runs with gap markers plus the injected compact footer.
 *
 * Pricing uses `tokenizer.countMessage` on the whole tool-result message for both the original and
 * each candidate replacement, matching context token savings including message framing. Region
 * objects and kept line indices are untouched; items are numbered consecutively as emitted. Returns
 * null when even the maximum-compaction projection costs more than `cap`.
 */
export function allocate(
	regions: readonly ShakeRegion[],
	results: SessionMessageEntry[],
	before: number,
	tokenizer: Tokenizer,
	input: PackingInput,
): PackingPlan | null {
	const { cap, priorities, footer, artifactId } = input;
	if (!Number.isSafeInteger(cap) || cap <= 0) throw new RangeError("cap must be a positive safe integer");
	if (!Number.isSafeInteger(before) || before < 0) {
		throw new RangeError("before must be a non-negative safe integer");
	}
	if (!Array.isArray(priorities) || priorities.length !== results.length) {
		throw new RangeError("priorities must have one score row per result");
	}

	const positions = new Map<SessionMessageEntry, number>();
	for (const [i, entry] of results.entries()) if (!positions.has(entry)) positions.set(entry, i);
	const docs: Doc[] = [];
	for (const region of regions) {
		if (region.kind !== "toolResult" || region.isError) continue;
		const step = positions.get(region.entry);
		if (step === undefined) throw new RangeError("region entry is not listed in results");
		const scores = priorities[step];
		const lines = region.originalText.split("\n");
		if (
			!Array.isArray(scores) ||
			scores.length !== lines.length ||
			!scores.every(s => typeof s === "number" && Number.isFinite(s))
		) {
			throw new RangeError("region scores must be finite numbers matching source line count");
		}
		const message = region.entry.message;
		if (message.role !== "toolResult") throw new TypeError("toolResult region has a non-tool message");
		const [block] = message.content;
		if (
			message.content.length !== 1 ||
			block === undefined ||
			block.type !== "text" ||
			block.text !== region.originalText
		) {
			throw new TypeError("toolResult region text must match the full source tool result");
		}
		docs.push({ lines, region, scores, message, full: tokenizer.countMessage(message), rank: new Array<number>(lines.length).fill(0) });
	}

	const ranking = docs
		.flatMap(({ scores }, d) => scores.map((s, i) => ({ s, d, i })))
		.sort((a, b) => b.s - a.s || b.d - a.d || a.i - b.i);
	for (const [k, entry] of ranking.entries()) docs[entry.d].rank[entry.i] = k;

	function choose(n: number) {
		const items: { region: ToolRegion; replacement: string; score: number }[] = [];
		let cost = before;
		for (const doc of docs) {
			const { lines, region, message, full, rank } = doc;
			const merged: number[] = [];
			let minRank = Number.POSITIVE_INFINITY;
			for (let i = 0; i < rank.length; i++) {
				const r = rank[i];
				if (r < minRank) minRank = r;
				if (r >= n) continue;
				// Short lines can cost less than the gap they would replace.
				const start = (merged.at(-1) ?? -1) + 1;
				if (i > start && i - start <= 3 && lines.slice(start, i).join("\n").length <= 16) {
					for (let k = start; k < i; k++) merged.push(k);
				}
				merged.push(i);
			}
			if (merged.length === lines.length) continue;
			const regionNumber = items.length + 1;
			const replacement = render(lines, merged, region.tokens, footer, regionNumber, artifactId);
			const actual = tokenizer.countMessage({ ...message, content: [{ type: "text", text: replacement }] });
			if (actual >= full) continue;
			cost -= full - actual;
			items.push({ region, replacement, score: 1 - minRank / ranking.length });
		}
		return { cost, items };
	}

	// Search for a feasible prefix without assuming token counts are additive across gaps.
	let low = 0;
	let high = ranking.length;
	let plan = choose(low);
	if (plan.cost > cap) return null;
	while (low + 1 < high) {
		const mid = low + Math.floor((high - low) / 2);
		const candidate = choose(mid);
		if (candidate.cost <= cap) {
			low = mid;
			plan = candidate;
		} else high = mid;
	}
	// Only the winning plan needs token counts without message framing.
	const items = plan.items.map<ProgressiveShakeItem>(({ region, replacement, score }, i) => ({
		region, level: "compact", replacement, replacementTokens: tokenizer.countTokens(replacement),
		regionNumber: i + 1, score,
	}));
	return { cost: plan.cost, items };
}
