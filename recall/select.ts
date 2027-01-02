import { nativeScores, type WindowsWorker } from "./native";
import { spanScores } from "./span";
import { marginalValue } from "./utility";
import { editLocations } from "./edit-location";

export interface Source {
	readonly call: string;
	readonly path: string;
	readonly lines: readonly string[];
	readonly shown: string;
	readonly search: boolean;
}

const coherenceWindow = 8;

interface Candidate {
	readonly doc: Source;
	readonly index: number;
	readonly text: string;
	readonly score: number;
}

// Promote neighbors of the best match only within the top set.
function coherent(ranked: readonly Candidate[]) {
	const [anchor] = ranked;
	const near = ranked.slice(0, coherenceWindow).filter(c => c.doc === anchor.doc && Math.abs(c.index - anchor.index) <= 5);
	return near.concat(ranked.filter(c => !near.includes(c)));
}

const common = new Set("and are can for from have into not that the this was what when where which with how please true false null return code file line function class import def self then only here show currently should there 이런 지금 해당 어떻게 알려줘 그대로 이전 다시 그럼".split(" "));
const terms = (s: string) => s.toLowerCase().match(/[\p{L}_][\p{L}\p{N}_]*/gu) ?? [];

type Panel = NonNullable<ReturnType<typeof shortlist>>;

// Score only current-branch omissions. Common words in repetitive logs must not crowd out identifiers.
function shortlist(query: string, docs: readonly Source[]) {
	const keys = new Set(terms(query).filter(word => word.length >= (/[가-힣]/.test(word) ? 2 : 3) && !common.has(word)));
	if (!keys.size) return;
	const frequency = new Map<string, number>();
	const hits = docs.map(doc => doc.lines.map(line => {
		const matched = [...new Set(terms(line).filter(w => keys.has(w)))];
		for (const term of matched) frequency.set(term, (frequency.get(term) ?? 0) + 1);
		return matched;
	}));
	if (!frequency.size) return;
	const scores = spanScores(query, docs);
	const shown = new Map<Source, ReadonlySet<string>>();
	const options: Candidate[] = [];
	for (const [i, doc] of docs.entries()) {
		const seen = new Set(doc.shown.split("\n").map(s => s.trim())).add("");
		shown.set(doc, seen);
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
	return { candidates: [...unique.values()], scores, hits, docs, shown };
}

interface Selection {
	readonly budget: number;
	readonly tokens: number;
	readonly bonus: number;
	readonly cost: (call: string, extra: string) => number;
	readonly worker?: WindowsWorker;
}

interface Block {
	readonly lines: readonly Candidate[];
	readonly extra: string;
	readonly cost: number;
}

function frame(lines: Candidate[], cost: Selection["cost"]): Block {
	lines.sort((a, b) => a.index - b.index);
	const extra = lines.map(c => `\n${c.text}`).join("");
	return { lines, extra, cost: cost(lines[0].doc.call, extra) };
}

const numbered = /^ *\d+[ \t]+(\S.*)$/;

// Keep the paid token footprint, including framing at each source. Only trade
// weak context for intact lines next to selected code in the same branch.
function extendSpans(chosen: Map<string, Block>, selection: Selection, shown: Panel["shown"]) {
	const selected = [...chosen.values()].flatMap(block => block.lines);
	const repeated = new Map<Source, Set<string>>();
	for (const { doc, text } of selected) {
		if (doc.search || repeated.has(doc) || !numbered.test(text)) continue;
		const seen = new Set<string>();
		const duplicates = new Set<string>();
		for (const line of doc.lines) {
			const body = numbered.exec(line)?.[1].trimEnd();
			if (!body) continue;
			if (seen.has(body)) duplicates.add(body);
			seen.add(body);
		}
		repeated.set(doc, duplicates);
	}
	function source(doc: Source, text: string) {
		const duplicates = repeated.get(doc);
		const body = numbered.exec(text)?.[1].trimEnd();
		return duplicates && body && !duplicates.has(body) && !/^(?:#|\/\/|\/\*|\*|"""|''')/.test(body)
			&& /[\p{L}_]{2}/u.test(body);
	}
	const anchors = selected.filter(c => source(c.doc, c.text));
	if (!anchors.length) return chosen;
	function* neighbors() {
		anchors.sort((a, b) => b.score - a.score);
		for (let distance = 1; distance <= coherenceWindow; distance++) {
			for (const { doc, index, score } of anchors) {
				for (const i of [index - distance, index + distance]) {
					const text = doc.lines[i];
					if (text && text.length <= 512 && source(doc, text) && !shown.get(doc)?.has(text.trim())) {
						yield { doc, index: i, score, text };
					}
				}
			}
		}
	}
	return exchange(chosen, selection, item => {
		if (anchors.includes(item)) return true;
		if (item.doc.search || numbered.test(item.text)) return false;
		const { call } = item.doc;
		return marginalValue(item.text, selection.cost(call, `\n${item.text}`) - selection.cost(call, "")) >= 0.14;
	}, neighbors());
}

// Price each exchange against the completed plan, never against unused note credit.
function exchange(chosen: Map<string, Block>, { cost, budget }: Selection,
	protect: (item: Candidate) => boolean, alternatives: Iterable<Candidate>) {
	const fixed = new Map<string, Block>();
	const spare: Candidate[] = [];
	let credit = 0;
	let retained = 0;
	for (const [call, block] of chosen) {
		const keep = block.lines.filter(item => /error|failed|exception|warning/i.test(item.text) || protect(item));
		retained += keep.length;
		if (keep.length) fixed.set(call, keep.length === block.lines.length ? block : frame(keep, cost));
		credit += block.cost - (fixed.get(call)?.cost ?? cost(call, ""));
		spare.push(...block.lines.filter(item => !keep.includes(item)));
	}
	if (!spare.length || credit <= 0) return chosen;
	let count = retained;
	const seen = new Set<string>();
	for (const block of fixed.values()) {
		budget -= Buffer.byteLength(block.extra);
		for (const item of block.lines) seen.add(item.text.trim());
	}
	function offer(item: Candidate) {
		const { call } = item.doc;
		const size = Buffer.byteLength(item.text) + 1;
		if (count >= coherenceWindow + 1 || size > budget || seen.has(item.text.trim())) return;
		const previous = fixed.get(call);
		const next = frame([...(previous?.lines ?? []), item], cost);
		const price = next.cost - (previous?.cost ?? cost(call, ""));
		if (price > credit) return;
		fixed.set(call, next);
		seen.add(item.text.trim());
		credit -= price;
		budget -= size;
		count++;
	}
	for (const item of alternatives) {
		if (count > coherenceWindow || credit <= 0) break;
		offer(item);
	}
	if (count === retained) return chosen;
	for (const item of spare) offer(item);
	return fixed;
}

// A dense region can be absent from the lexical shortlist. Reuse the fitted
// span head's full view scores; do not send another batch to the worker.
function recoverRegions(chosen: Map<string, Block>, selection: Selection, ranked: readonly Candidate[],
	{ docs, scores, hits, shown }: Panel) {
	function* regions() {
		const options: Candidate[] = [];
		for (const [i, doc] of docs.entries()) {
			if (doc.search) continue;
			const visible = shown.get(doc);
			const kept = chosen.get(doc.call)?.lines;
			for (const [index, probability] of scores[i].entries()) {
				if (probability < 0.5) continue;
				const text = doc.lines[index];
				const body = numbered.exec(text)?.[1];
				if (!body || text.length > 512 || /^(?:#|\/\/|\*)/.test(body) || !/[\p{L}_]{2}/u.test(body)) continue;
				const trimmed = text.trim();
				if (visible?.has(trimmed) || kept?.some(line => line.text.trim() === trimmed)) continue;
				const support = scores[i].slice(Math.max(0, index - 3), index + 4).reduce((sum, p) => sum + p, 0) / 7;
				options.push({ doc, index, text, score: probability + support });
			}
		}
		const base = new Map<string, number>();
		const best = options.sort((a, b) => b.score - a.score).slice(0, 48).map(item => {
			const { call } = item.doc;
			const before = base.get(call) ?? selection.cost(call, "");
			base.set(call, before);
			const price = selection.cost(call, `\n${item.text}`) - before;
			return { ...item, score: item.score / Math.sqrt(Math.max(10, price)) };
		});
		yield* best.sort((a, b) => b.score - a.score);
	}
	// A low span score alone cannot displace a strong, multi-term match.
	// Use the native ranking here, not the score inherited by adjacent lines.
	return exchange(chosen, selection, item => {
		const i = docs.indexOf(item.doc);
		return scores[i][item.index] >= 0.025 ||
			(hits[i][item.index].length >= 2 && ranked.includes(item) && item.score >= ranked[0].score * 0.5);
	}, regions());
}

function nextEdit(chosen: Map<string, Block>, selection: Selection, { docs, shown }: Panel,
	predictions: ReturnType<typeof editLocations>) {
	if (![...chosen.values()].some(block => block.lines.some(c => !c.doc.search && numbered.test(c.text)))) return chosen;
	function* alternatives() {
		const selected = new Set([...chosen.values()].flatMap(block => block.lines.map(c => c.text.trim())));
		const options: Candidate[] = [];
		for (const [i, doc] of docs.entries()) {
			if (doc.search) continue;
			const visible = shown.get(doc);
			const base = selection.cost(doc.call, "");
			for (const [index, prediction] of predictions[i].entries()) {
				if (prediction.score <= 0) continue;
				const text = doc.lines[index];
				if (text.length > 512 || !numbered.test(text)) continue;
				const trimmed = text.trim();
				if (visible?.has(trimmed) || selected.has(trimmed)) continue;
				const price = selection.cost(doc.call, `\n${text}`) - base;
				options.push({ doc, index, text, score: prediction.score / Math.sqrt(Math.max(10, price)) });
			}
		}
		yield* options.sort((a, b) => b.score - a.score);
	}
	return exchange(chosen, selection, c => !numbered.test(c.text) ||
		predictions[docs.indexOf(c.doc)][c.index].retain, alternatives());
}

export async function select(query: string, docs: readonly Source[], selection: Selection): Promise<ReadonlyMap<string, string>> {
	let { budget, tokens } = selection;
	const { cost, worker } = selection;
	const panel = shortlist(query, docs);
	if (!panel) return new Map();
	const candidates = panel.candidates.filter(c => Buffer.byteLength(c.text) + 1 <= budget);
	if (!candidates.length) return new Map();
	const pending = candidates.length > 1 ? nativeScores({
		query: query.slice(-1000), lines: candidates.map(c => c.text),
		domain: candidates.every(c => c.doc.search) ? "search" : "code",
	}, worker) : undefined;
	// The temporal readout needs no worker scores. Overlap it with the existing request.
	const locations = docs.some(doc => !doc.search && doc.lines.some(line => numbered.test(line)))
		? editLocations(query, docs, panel.scores) : undefined;
	const scores = await pending;
	const ranked = scores ? candidates.map((c, i) => ({ ...c, score: c.score * (0.5 + scores[i]) }))
		.sort((a, b) => b.score - a.score) : candidates;
	// Cache each accepted block's framed cost.
	const chosen = new Map<string, Block>();
	// Fund at most one additional line out of note savings.
	let count = 0;
	for (const item of coherent(ranked.filter(c => c.score >= ranked[0].score * 0.25))) {
		const size = Buffer.byteLength(item.text) + 1;
		if (size > budget) continue;
		const { call } = item.doc;
		const previous = chosen.get(call);
		const block = frame([...(previous?.lines ?? []), item], cost);
		const price = block.cost - (previous?.cost ?? cost(call, ""));
		if (count === coherenceWindow) {
			if (price > selection.bonus || marginalValue(item.text, price) < 0.14) continue;
			chosen.set(call, block);
			break;
		}
		if (price > tokens) continue;
		tokens -= price;
		budget -= size;
		chosen.set(call, block);
		if (++count === coherenceWindow && !selection.bonus) break;
	}
	const result = recoverRegions(extendSpans(chosen, selection, panel.shown), selection, ranked, panel);
	const final = locations ? nextEdit(result, selection, panel, locations) : result;
	return new Map(Array.from(final, ([call, block]) => [call, block.extra]));
}
