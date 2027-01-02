// Ridge logistic head fit with MLX on 1,063 public task logs. OMP 19.9.1
// produced 936 tests and 412 window masks; the latter used frozen Medium scores.
const weights = [
	8.240294456481934, 0.9226136207580566, -0.8293785452842712, -1.0621012449264526,
	0.038092926144599915, 0.6731633543968201, 0.23060761392116547, -0.21126337349414825,
	-0.3920395076274872, 0.0683603286743164, -0.3242310583591461, -0.2519111931324005,
	-0.8910495042800903, -0.07658009231090546, -0.4596743881702423, 0.1488231122493744,
	-0.06269458681344986, 0.15770506858825684, 0.248315691947937, -0.3200424015522003,
	0.36336958408355713, 0.19854119420051575, -0.6655903458595276, 0.15507352352142334,
	-0.03725238889455795, -0.18535573780536652,
] as const;

export function terms(text: string) {
	return new Set(text.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu));
}

// Compare both sides of the actual cut, not just the amount of repetition.
function evidence(lines: readonly string[], visible: ReadonlySet<number>, question: ReadonlySet<string>) {
	const forms = lines.map(line => line.trim().replace(/\d+/g, "#"));
	const frequency = new Map<string, number>();
	for (const form of forms) frequency.set(form, (frequency.get(form) ?? 0) + 1);
	const seen = new Set<string>();
	const missing = new Set<string>();
	let gaps = 0;
	let longest = 0;
	let run = 0;
	function summarize(shown: boolean) {
		let count = 0;
		let chars = 0;
		let unique = 0;
		let hits = 0;
		let best = 0;
		let diagnostics = 0;
		let locations = 0;
		let assertions = 0;
		let progress = 0;
		for (const [i, line] of forms.entries()) {
			if (shown !== visible.has(i) || !line) continue;
			count++;
			chars += line.length;
			if (frequency.get(line) === 1) unique++;
			const words = terms(lines[i]);
			let matches = 0;
			for (const word of words) {
				if (!question.has(word)) continue;
				matches++;
				if (shown) seen.add(word);
				else if (!seen.has(word)) missing.add(word);
			}
			if (matches) hits++;
			best = Math.max(best, matches / Math.sqrt(Math.max(1, words.size)));
			if (/\b(?:fail(?:ed|ure|s)?|fatal|panic(?:ked)?|traceback|\w*error|\w*exception|denied|not found|timed out)\b|^[×✗✕]/i.test(line)) diagnostics++;
			if (/:#(?:\s|:|$)|\bline #|^at |^File "|\(#,#\)/.test(line)) locations++;
			if (/^(?:E\s|>\s|[-+] )|\b(?:assert(?:ion)?|expected|received|actual|mismatch|got|want)\b/i.test(line)) assertions++;
			if (/\b(?:passed|pass|ok|skipped|checking|compiling|running|completed)\b/i.test(line)) progress++;
		}
		return [Math.log1p(count), Math.log1p(chars), unique / Math.max(1, count), Math.log1p(hits), best,
			Math.log1p(diagnostics), Math.log1p(locations), Math.log1p(assertions), Math.log1p(progress)] as const;
	}
	const visibleFeatures = summarize(true);
	const omittedFeatures = summarize(false);
	for (let i = 0; i < lines.length; i++) {
		if (visible.has(i)) run = 0;
		else {
			if (!run) gaps++;
			longest = Math.max(longest, ++run);
		}
	}
	return [1, ...omittedFeatures, ...visibleFeatures, visible.size / Math.max(1, lines.length),
		Math.log1p(gaps), Math.log1p(longest), Number(visible.has(0)), Math.log1p(missing.size),
		Math.log1p(seen.size), Math.log1p(question.size)] as const;
}

/** Estimated risk of at least one labeled line outside the zero-based visible set. */
export function omissionRisk(lines: readonly string[], visible: ReadonlySet<number>, query: string | ReadonlySet<string>): number {
	if (visible.size === lines.length) return 0;
	const question = typeof query === "string" ? terms(query.slice(0, 700)) : query;
	const features = evidence(lines, visible, question) satisfies { readonly length: typeof weights.length };
	const logit = features.reduce<number>((sum, value, i) => sum + weights[i] * value, 0);
	return 1 / (1 + Math.exp(-logit));
}