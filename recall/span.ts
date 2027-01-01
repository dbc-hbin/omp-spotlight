import weights from "./weights.json";

type DocumentView = { readonly path: string; readonly lines: readonly string[] };

const STOP = new Set([
	"the", "and", "for", "not", "from", "none", "this", "self", "with", "return", "true", "false", "def", "class",
]);
const LOCAL = [14, 15, 16, 17, 24, 26, 27, 28, 29, 30, 31] as const;

function words(text: string) {
	const result = new Set<string>();
	// Python's Unicode \w includes letters and numbers, unlike JS \w.
	for (const word of text.toLowerCase().match(/[a-z_][\p{L}\p{N}_.]{2,}/gu) ?? []) {
		for (const part of word.split(/[_.]/)) {
			if ([...part].length > 2 && !STOP.has(part)) result.add(part);
		}
	}
	return result;
}

function overlap(tokens: ReadonlySet<string>, other: ReadonlySet<string>) {
	let count = 0;
	for (const token of tokens) if (other.has(token)) count++;
	return count;
}

function increment(counts: Map<string, number>, key: string) {
	counts.set(key, (counts.get(key) ?? 0) + 1);
}

function collect(documents: readonly DocumentView[]) {
	const frequencies = new Map<string, number>();
	const counts = new Map<string, number>();
	const latest = new Map<string, Map<string, number>>();
	const views = documents.map(({ path, lines }, i) => {
		const seen = latest.get(path) ?? new Map<string, number>();
		latest.set(path, seen);
		const context = new Set<string>();
		const rows = lines.map(line => {
			seen.set(line, i);
			const body = line.replace(/^ *\p{Nd}+[ \t]/u, "");
			const indent = body.match(/^[\p{White_Space}\x1c-\x1f]*/u)?.[0].length ?? 0;
			const code = body.slice(indent).replace(/(?<![\p{White_Space}\x1c-\x1f])[\p{White_Space}\x1c-\x1f]+$/u, "");
			increment(counts, code);
			const tokens = words(code);
			for (const token of tokens) {
				context.add(token);
				increment(frequencies, token);
			}
			return { line, code, indent, tokens };
		});
		return { path, seen, context, rows };
	});
	return { views, frequencies, counts };
}

// The fitted layout is 32 line features, 22 neighborhood summaries, 24 view
// features and 11 recency interactions. Missing neighbors are zero, not omitted.
function summaries(rows: readonly Float32Array[], center?: number) {
	const result = new Float32Array(2 * LOCAL.length);
	const maxima = result.subarray(LOCAL.length);
	const start = center === undefined ? 0 : Math.max(0, center - 5);
	const end = center === undefined ? rows.length : Math.min(rows.length, center + 6);
	for (let i = start; i < end; i++) {
		for (let k = 0; k < LOCAL.length; k++) {
			const value = rows[i][LOCAL[k]];
			result[k] += value;
			maxima[k] = Math.max(maxima[k], value);
		}
	}
	const divisor = center === undefined ? rows.length : 11;
	for (let k = 0; k < LOCAL.length; k++) result[k] /= divisor;
	return result;
}

function score(features: readonly number[]) {
	const { mean, scale, u, w, b, v } = weights;
	const hidden = new Float32Array(b.length);
	let linear = 0;
	for (let k = 0; k < features.length; k++) {
		const x = Math.fround(Math.fround(Math.fround(features[k]) - mean[k]) / scale[k]);
		linear += x * u[k];
		const row = w[k];
		for (let h = 0; h < hidden.length; h++) hidden[h] += x * row[h];
	}
	for (let h = 0; h < hidden.length; h++) linear += Math.tanh(hidden[h] + b[h]) * v[h];
	return 1 / (1 + Math.exp(-linear));
}

export function spanScores(query: string, documents: readonly DocumentView[]): number[][] {
	const question = query.toLowerCase();
	const terms = words(query);
	const last = words(documents.slice(-3).map(view => `open ${view.path}`).join(" "));
	const { views, frequencies, counts } = collect(documents);
	return views.map(({ path, seen, context, rows }, i) => {
		const n = rows.length;
		if (!n) return [];
		const age = views.length - i;
		const name = path.slice(path.lastIndexOf("/") + 1).toLowerCase();
		const pathOverlap = overlap(words(path), terms);
		let scopeOverlap = 0;
		const base = rows.map(({ line, code, indent, tokens }, z) => {
			const length = [...code].length;
			const declaration = /^(?:async )?(?:def |class |function )/.test(code);
			let matches = 0;
			let rarity = 0;
			for (const term of tokens) {
				if (!terms.has(term)) continue;
				matches++;
				rarity += 1 / Math.sqrt(frequencies.get(term) ?? 1);
			}
			if (declaration) scopeOverlap = matches;
			return Float32Array.of(
				i / views.length, 1 / age, Number(age <= 2), Math.log1p(n) / 7,
				z / Math.max(1, n - 1), Math.min(z, n - z - 1, 15) / 15,
				pathOverlap / 5, Number(question.includes(name)), Number(name.includes("test")), Number(name.includes("init")),
				Number(seen.get(line) === i), 1 / (counts.get(code) ?? 1),
				Math.min(length / 100, 1.5), Math.min(indent / 24, 1), Number(length > 5),
				Number(/^(#|\/\/|\*)/.test(code)), Number(declaration), Number(/^(if |elif |else:|for |while )/.test(code)),
				Number(/^(return|raise|yield|assert)/.test(code)), Number(/^(import |from )/.test(code)),
				Number(code.includes("=")), Number(code.includes("(")), Number(code.includes(":")),
				Number(code.endsWith(":")), Number(/[a-zA-Z]/.test(code)),
				tokens.size / 6, matches / 4, matches / Math.max(1, tokens.size), rarity,
				overlap(tokens, last) / 4, scopeOverlap / 5, Number(length > 6 && question.includes(code.toLowerCase())),
			);
		});
		const region = [overlap(context, terms) / 12, overlap(context, last) / 12, ...summaries(base)];
		return base.map((row, z) => score([
			...row, ...summaries(base, z), ...region, ...LOCAL.map(k => row[1] * row[k]),
		]));
	});
}
