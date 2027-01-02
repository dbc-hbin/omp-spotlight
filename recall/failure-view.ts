import { windowFormat } from "./window-format";

const section = /^=+ (?:FAILURES|ERRORS|PASSES|short test summary info|warnings summary) =+/;
const outcome = /^(?:=+ )?(?:no tests collected, )?\d+ (?:failed|passed|errors?|warnings?|skipped|xfailed|xpassed)\b.*\bin \d/;
const diagnostic = /^(?:E(?:\s|$)|>\s|FAILED\b|ERROR\b|FAIL:|ImportError while importing|Hint:|!{3})|\s(?:FAILED|ERROR)(?:\s|$)/;
const exception = /\b(?:\w*(?:Error|Exception|Warning)|error|WARNING|WARN)(?::|$)|^(?:During handling of|The above exception was)/;
const statusLine = /^(?:Exit code:|\[Command finished with exit code |<Observation truncated)/;
const progress = /^(?:=+ test session starts|(?:collecting .*?)?collected \d+ items?|(?:\S+\.py )?[.EFsxX]+ *(?:\[ *\d+%\])?\s*$|\S+\.py::\S+ (?:PASSED|SKIPPED|XFAIL)|(?:PASSED|SKIPPED|XFAIL) )/;
const location = /^(?:\S+\.py[wx]?|<[^>]+>):\d+:/;

/** Omit runner scaffolding only in recognized pytest transcripts. Retain exact positions via the same
 * counted gaps and references as recovered windows, including repeated outcomes at different offsets. */
export function failureView(text: string, query: string, status: string, url: string): string | undefined {
	if (!text.includes("===") || /(?:local|ssh|proc|agent):\/\/|\[exit code\b/i.test(text)) return;
	if (/\b(?:passed tests|passing tests|full (?:output|log)|all (?:output|logs?))\b|전체 (?:로그|출력)|통과한 테스트/i.test(query)) return;
	if (text.includes("warnings summary") && /\bwarnings?\b|경고/i.test(query)) return;
	const raw = text.split("\n");
	const lines = text.includes("\x1b") ? raw.map(line => line.replace(/\x1b\[[\d;]*m/g, "")) : raw;
	if (lines.some(line => /[\x00-\x08\x0b-\x1f\x7f-\x9f]/.test(line))) return;
	if (lines.length > 1024 || !lines.some(line => section.test(line))) return;
	const keep = new Set<number>();
	let statement = false;
	let traceback = false;
	let complete = false;
	let last = 0;
	const concise = lines.some(line => /^Exit code: [1-9]\d*$/.test(line)) && lines.some(line => /^(?:FAILED|ERROR) /.test(line));
	const truncated = concise && text.includes("<Observation truncated");
	// A summary-only fragment has no trace to associate the leading progress bar with.
	let sawProgress = truncated && !lines.some(line => /^(?:E|>)\s/.test(line));
	const seenErrors = new Set<string>();
	let warning = false;
	for (const [i, line] of lines.entries()) {
		if (line.trim()) last = i;
		if (/^\[STDERR\]/.test(line)) {
			for (let j = i; j < lines.length; j++) keep.add(j);
			break;
		}
		if (/^\s*Traceback \(most recent call last\):/.test(line)) traceback = true;
		if (truncated && /^=+ warnings summary /.test(line)) warning = true;
		else if (section.test(line)) warning = false;
		if (truncated && line.startsWith("Exit code: ") && status === `[exit code ${line.slice(11)}]`) continue;
		if (truncated && /^_+ ERROR at /.test(line)) continue;
		if (truncated && /: in \w+/.test(line) && location.test(line)) {
			// Keep the first failing frame for repeated errors. Identifiers still appear
			// in the failure summary, and each E line retains its own position.
			const error = lines[i + 2];
			if (error?.startsWith("E   ") && /^\s+\S/.test(lines[i + 1])) {
				if (seenErrors.has(error)) continue;
				seenErrors.add(error);
			}
		}
		if (traceback || (!warning && exception.test(line)) || statusLine.test(line) ||
			(section.test(line) && (!truncated || line.includes("short test summary"))) ||
			(progress.test(line) && !(concise && sawProgress && line.includes("%]"))) ||
			location.test(line) || /^\s*File ".+", line \d+/.test(line)) keep.add(i);
		if (line.includes("%]")) sawProgress = true;
		if (!concise && location.test(line)) {
			for (let j = i + 1; j < lines.length && /^\s+\S/.test(lines[j]); j++) keep.add(j);
		}
		if (!concise && /^(?:_ ){10,}$/.test(line)) keep.add(i);
		if (!concise && /^-+ Captured (?:stdout|stderr)/.test(line)) {
			for (let j = i; j < lines.length && lines[j].trim() && !section.test(lines[j]); j++) keep.add(j);
		}
		if (traceback && exception.test(line)) traceback = false;
		if (diagnostic.test(line) || outcome.test(line)) {
			complete = true;
			keep.add(i);
		}
		if (/^_+ (?!_ )/.test(line) && !truncated) keep.add(i);
		if (!concise && /^(?:platform |rootdir:|configfile:|plugins:)/.test(line)) keep.add(i);
		// Continued arguments do not repeat the '>' prefix. Collection errors may instead follow plain source.
		statement = /^>\s/.test(line) || (statement && /^\s+\S/.test(line));
		if (statement || (!truncated && /^\s+(?:assert\b|self\.assert[A-Z]|raise\b|with (?:pytest\.)?raises\()/.test(line))) keep.add(i);
		if (!truncated && /^E\s/.test(line)) {
			for (let j = i - 1; j >= 0 && /^\s+\S/.test(lines[j]); j--) keep.add(j);
		}
		if (/^>\s/.test(line) && text.length < 1800) {
			for (let j = i - 1; j >= 0 && /^\s+\S/.test(lines[j]); j--) keep.add(j);
		}
	}
	if (!complete) return;
	keep.add(last);
	const rendered = windowFormat(raw, status, url)?.(keep);
	return rendered && truncated ? groupSummaries(rendered) : rendered;
}

// Different suites in the same file can share a long stem, as can pytest's
// indented traceback. Never nest another abbreviation inside a prefix group.
function groupSummaries(text: string) {
	const lines = text.split("\n");
	const result: string[] = [];
	for (let i = 0; i < lines.length;) {
		const line = lines[i++];
		const file = /^(?:(?:ERROR|FAILED) [\w./+-]+\.py::|E {4,})/.exec(line)?.[0];
		if (!file || line.includes("::test_{")) {
			result.push(line);
			continue;
		}
		const start = i - 1;
		let prefix = line;
		while (lines[i]?.startsWith(file) && !lines[i].includes("::test_{")) {
			const next = lines[i++];
			let j = file.length;
			while (j < prefix.length && prefix[j] === next[j]) j++;
			prefix = prefix.slice(0, j);
		}
		if (i - start < 2 || (prefix.length < 16 && i - start < 10)) {
			result.push(...lines.slice(start, i));
			continue;
		}
		result.push(`[prepend to next ${i - start} lines] ${prefix}`);
		for (let j = start; j < i; j++) result.push(lines[j].slice(prefix.length));
	}
	return result.join("\n");
}
