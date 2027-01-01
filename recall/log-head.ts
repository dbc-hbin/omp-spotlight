// MLX logistic head, calibrated on three out-of-fold partitions of 210 public
// failure logs. The 60 runner augmentations contribute only to the base fit.
const weights = [
	-1.1882083415985107, 0.5899149775505066, 1.1652911901474, 0.28313007950782776,
	0.3749467432498932, 0.09571042656898499, 0.3325261175632477, -0.12835562229156494,
	0.3051016926765442, 0.3592858612537384, 0.8348016142845154, -0.3596669137477875,
	-0.021021787077188492, -0.4456486105918884, -1.061806321144104, 1.5018805265426636,
	1.3357824087142944, -0.2536030113697052, 0.3249243199825287, 0.6019227504730225,
] as const;

/** Per-line probability of diagnostic usefulness on a bounded code-prior shortlist. */
export function diagnosticScores(lines: readonly string[], query: string, prior: readonly number[]): number[] {
	if (!lines.length) return [];
	const terms = new Set(query.toLowerCase().match(/[a-z0-9_]{3,}/g));
	const logits = prior.map(p => Math.log((p + 1e-6) / (1 - p + 1e-6)));
	const mean = logits.reduce((sum, value) => sum + value, 0) / lines.length;
	const text = lines.map(line => line.trim());
	const failures = text.map(line => Number(/\b(?:fail(?:ed|ure)?|error|panic(?:ked)?|traceback|fatal)\b|\w+(?:error|exception):|^[×✗✕]/i.test(line)));
	return text.map((line, i) => {
		const words = new Set(line.toLowerCase().match(/[a-z0-9_]{3,}/g));
		let matches = 0;
		for (const word of words) if (terms.has(word)) matches++;
		const features = [
			1, logits[i] / 4, (logits[i] - mean) / 4,
			((logits[i - 1] ?? mean) + (logits[i + 1] ?? mean) - 2 * mean) / 4,
			failures[i], failures[i - 1] ?? 0, failures[i + 1] ?? 0,
			Math.min(matches, 4), matches / Math.max(words.size, 1),
			Number(/^(?:E\s+|>\s+assert\b)|\b(?:assert(?:ion)?|expected|received|actual|got|want)\b/i.test(line)),
			Number(/^(?:[-+] |left:|right:|\^|\d+\s*\||\s*\|)/.test(line)),
			Number(/:\d+\b|\bline \d+|\(\d+,\d+\)/.test(line)),
			Number(/^(?:at |File "|❯ |--> )/.test(line)),
			Number(/\b(?:passed|pass|ok|skipped|compiling|checking)\b/i.test(line)),
			Number(/\b(?:warning|warnings|deprecated|warn)\b/i.test(line)),
			Number(/\b\d+ (?:passed|failed|errors?)\b|short test summary|test suites?:/i.test(line)),
			Number(/^(?:[-=_*]{4,}|\.{4,}|\[\s*\d+%\])/.test(line)),
			Number(/^\s/.test(lines[i])), Math.min(1, line.length / 120), i / lines.length,
		] as const satisfies { readonly length: typeof weights.length } & readonly number[];
		const score = features.reduce<number>((sum, value, j) => sum + value * weights[j], 0);
		return 1 / (1 + Math.exp(-score));
	});
}
