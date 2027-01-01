import { nativeScores, type WindowsWorker } from "./native";
import { spanScores } from "./span";

export interface Source {
	readonly call: string;
	readonly path: string;
	readonly lines: readonly string[];
	readonly shown: string;
	readonly search: boolean;
}

const maxLines = 8;

interface Candidate {
	readonly doc: Source;
	readonly index: number;
	readonly text: string;
	readonly score: number;
}

// Promote neighbors of the best match only within the top set.
function coherent(ranked: readonly Candidate[]) {
	const [anchor] = ranked;
	const near = ranked.slice(0, maxLines).filter(c => c.doc === anchor.doc && Math.abs(c.index - anchor.index) <= 5);
	return near.concat(ranked.filter(c => !near.includes(c)));
}

const common = new Set("and are can for from have into not that the this was what when where which with how please true false null return code file line function class import def self then only here show currently should there 이런 지금 해당 어떻게 알려줘 그대로 이전 다시 그럼".split(" "));
const terms = (s: string) => s.toLowerCase().match(/[\p{L}_][\p{L}\p{N}_]*/gu) ?? [];

// Score only current-branch omissions. Common words in repetitive logs must not crowd out identifiers.
function shortlist(query: string, docs: readonly Source[]) {
	const keys = new Set(terms(query).filter(word => word.length >= (/[가-힣]/.test(word) ? 2 : 3) && !common.has(word)));
	if (!keys.size) return [];
	const frequency = new Map<string, number>();
	const hits = docs.map(doc => doc.lines.map(line => {
		const matched = [...new Set(terms(line).filter(w => keys.has(w)))];
		for (const term of matched) frequency.set(term, (frequency.get(term) ?? 0) + 1);
		return matched;
	}));
	if (!frequency.size) return [];
	const scores = spanScores(query, docs);
	const options: Candidate[] = [];
	for (const [i, doc] of docs.entries()) {
		const seen = new Set(doc.shown.split("\n").map(s => s.trim())).add("");
		const overlaps = hits[i].map(words => words.reduce((sum, word) => sum + (word.includes("_") ? 2 : 1) /
			Math.sqrt(frequency.get(word) ?? 1), 0));
		for (const [index, text] of doc.lines.entries()) {
			if (text.length > 512 || seen.has(text.trim())) continue;
			const direct = overlaps[index];
			const neighbor = Math.max(...overlaps.slice(Math.max(0, index - 2), index + 3));
			const probability = Math.sqrt(scores[i][index]);
			if (direct === 0 && (probability < 0.65 || neighbor === 0)) continue;
			const relevance = direct + 0.2 * neighbor;
			options.push({ doc, index, text, score: relevance * (0.55 + 0.45 * probability) });
		}
	}
	const unique = new Map<string, Candidate>();
	let length = 0;
	for (const item of options.reverse().sort((a, b) => b.score - a.score)) {
		const key = item.text.trim();
		if (unique.has(key) || length + item.text.length > 8192) continue;
		unique.set(key, item);
		length += item.text.length;
		if (unique.size === 48) break;
	}
	return [...unique.values()];
}

interface Selection {
	readonly budget: number;
	readonly tokens: number;
	readonly cost: (call: string, extra: string) => number;
	readonly worker?: WindowsWorker;
}

export async function select(query: string, docs: readonly Source[], selection: Selection): Promise<ReadonlyMap<string, string>> {
	let { budget, tokens } = selection;
	const { cost, worker } = selection;
	const candidates = shortlist(query, docs).filter(c => Buffer.byteLength(c.text) + 1 <= budget);
	if (!candidates.length) return new Map();
	const scores = candidates.length > 1 ? await nativeScores({
		query: query.slice(-1000), lines: candidates.map(c => c.text),
		domain: candidates.every(c => c.doc.search) ? "search" : "code",
	}, worker) : undefined;
	const ranked = scores ? candidates.map((c, i) => ({ ...c, score: c.score * (0.5 + scores[i]) }))
		.sort((a, b) => b.score - a.score) : candidates;
	// Cache each accepted block's framed cost.
	const chosen = new Map<string, Readonly<{ lines: readonly Candidate[]; extra: string; cost: number }>>();
	let count = 0;
	for (const item of coherent(ranked.filter(c => c.score >= ranked[0].score * 0.25))) {
		const size = Buffer.byteLength(item.text) + 1;
		if (size > budget) continue;
		const { call } = item.doc;
		const previous = chosen.get(call);
		const lines = [...(previous?.lines ?? []), item].sort((a, b) => a.index - b.index);
		const extra = lines.map(c => `\n${c.text}`).join("");
		const total = cost(call, extra);
		const price = total - (previous?.cost ?? cost(call, ""));
		if (price > tokens) continue;
		tokens -= price;
		budget -= size;
		chosen.set(call, { lines, extra, cost: total });
		if (++count === maxLines) break;
	}
	return new Map(Array.from(chosen, ([call, block]) => [call, block.extra]));
}
