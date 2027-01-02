import { windowFormat, type WindowFormat } from "./window-format";

const session = "============================= test session starts ==============================";
const invocation = /^(([\w./+-]*\/)?[\w+-]+\.py::(?:\w+::)*test_)(\S+)(.*)$/;
const collection = /^collecting \.\.\. collected (\d+) items(?: \/ (\d+) deselected \/ (\d+) selected)?$/;
const command = /^\[Command finished with exit code (-?\d+)\]$/;
const progress = /^(.* PASSED) +\[ *(\d{1,3})%\]$/;
const failures = "=================================== FAILURES ===================================";
const standalone = /^(?:PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)$/;
const reserved = /^(?:pytest$|#\d|\d+-\d+=\d+ selected$|exit=|::|\.\/\w+\+|!\d+$|FAILURES$|__FAILED__$|self=<FAILED>$|(?:[\w./+-]*\/)?\w+:test_\w+(?: |$))| PASS(?:ED)? \d+%$/;

// Pytest's standard progress column is right-aligned at 79, or separated
// by one space for long node IDs. Only shorten exact matches to this layout.
function progressView(line: string, output: string) {
	const match = /^ PASSED +\[ *\d+%\]$/.test(output) && progress.exec(line);
	if (!match) return output;
	const percent = match[2];
	const label = `[${percent.padStart(3)}%]`;
	const raw = match[1].padEnd(Math.max(79 - label.length, match[1].length + 1)) + label;
	return line === raw ? ` PASS ${percent}%` : output;
}

// In selected runs, dir/stem:test_name means dir/test_stem.py::test_name. A sibling
// ./part+suffix reuses dir and stem through its final underscore, replacing
// the last part; its function is test_<new stem>_<suffix>.
function selectedNode(path: string, name: string, previous: string) {
	const node = /^([\w./+-]*\/)?test_(\w+)\.py::test_$/.exec(path);
	if (!node || !/^\w+$/.test(name)) return path + name;
	const [, dir = "", stem] = node;
	const sibling = /^(.+_)([^_]+)$/.exec(stem);
	if (sibling && previous.startsWith(`${dir}test_${sibling[1]}`) &&
		/^[^_/]+\.py::test_$/.test(previous.slice(dir.length + 5 + sibling[1].length)) &&
		name.startsWith(`${stem}_`) && name.length > stem.length + 1) {
		return `./${sibling[2]}+${name.slice(stem.length + 1)}`;
	}
	return `${dir}${stem}:test_${name}`;
}

// Only abbreviate the exact 80-column title and unittest repr generated
// from the last failed module.py::Class::method. Keep source code literal.
function failureLabels(line: string) {
	const match = /(?:^|\/)(\w+)\.py::(\w+)::(test_\w+) FAILED$/.exec(line);
	if (!match) return;
	const [, module, suite, method] = match;
	const middle = ` ${suite}.${method} `;
	if (middle.length > 78) return;
	const title = ("_".repeat(Math.floor((80 - middle.length) / 2)) + middle).padEnd(80, "_");
	return { title, self: `self = <${module}.${suite} testMethod=${method}>` };
}

export function testEvents(
	lines: readonly string[], query: string, status: string, url: string, format: WindowFormat | undefined,
	fits: (s: string) => boolean,
): string | undefined {
	const start = lines.indexOf(session);
	if (start < 0 || !/^platform \S+ -- Python .+, pytest-/.test(lines[start + 1]) || lines.lastIndexOf(session) !== start) return;
	const count = lines.findIndex((line, i) => i > start && (collection.test(line) || /^collected \d+ items$/.test(line)));
	if (count < 0) return;
	const plain = format;
	if (!plain) return;
	const keep = new Set([start, count]);
	const details = new Set<number>();
	const outcomes = new Map<string, number>();
	let running = true;
	let failure = false;
	let events = 0;
	let execution = -1;
	let config = -1;
	let output = -1;
	let failed = -1;
	for (let i = 0; i < lines.length; i++) {
		const line = lines[i];
		if (i > start && i < count && /^configfile: \S/.test(line)) config = i;
		if (i > count && /^\[Execution time: [\d.]+\]$/.test(line)) execution = i;
		// Preserve the final printed value before a separate outcome, or
		// before the shell trailer when it interrupted a verbose test.
		if (running && events && (standalone.test(line) || /^\[Current working directory: /.test(line))) {
			let j = i - 1;
			while (j > count && lines[j] === "") j--;
			if (j > count && !keep.has(j)) output = j;
		}
		if (/^={3,} /.test(line) && i > count) {
			running = false;
			failure = /^=+ (?:FAILURES|ERRORS) =+$/.test(line);
		}
		if (running && i > count && (invocation.test(line) || /\.py [.\w]*[FE][.\w]* +\[ *\d+%\]$/.test(line))) {
			events++;
			keep.add(i);
			const result = /^(\S+\.py::\S+) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?: +\[ *\d+%\])?$/.exec(line);
			if (result) outcomes.set(`${result[2]} ${result[1]}`, i + 1);
			if (result?.[2] === "FAILED") failed = i;
		} else if (/^(?:PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b|^Exit code: |^=+ \d+ .* in .* =+ *$/.test(line) ||
			command.test(line) || /^=+ (?:FAILURES|ERRORS|short test summary info) =+$/.test(line) ||
			(failure && /^(?:_+ \S|self = | +\S|>|E |[\w./+-]+\.py:\d+:)/.test(line))) {
			keep.add(i);
		} else if (i > count && !running) details.add(i);
	}
	if (!events) return;
	if (lines.at(-1) === "") keep.add(lines.length - 1);
	const platform = new Set(keep).add(start + 1);
	const rich = new Set([...platform, ...details]);
	const full = plain(rich);
	if (fits(full)) return full;
	const diagnostic = new Set(keep);
	for (const i of details) {
		if (/^(?:-- Docs: |\[Current working directory: |\[Execution time: )/.test(lines[i])) continue;
		diagnostic.add(i);
	}
	const focused = plain(diagnostic);
	const fallback = fits(focused) ? focused : undefined;
	if (fallback && execution < 0 && output < 0) return fallback;

	// Each abbreviation represents exactly one source line. Expand after
	// window references, tracking the preceding invocation across gaps.
	if (lines.some(line => reserved.test(line))) return fallback;
	const selected = collection.exec(lines[count])?.[3];
	const labels = failed >= 0 ? failureLabels(lines[failed]) : undefined;
	let prefix = "";
	let directory = "";
	const compact = windowFormat(lines.map((line, i) => {
		if (i === start) return "pytest";
		if (i === count) return line.replace(collection, (_, n, d, s) => d ? `${n}-${d}=${s} selected` : `#${n}`);
		if (line === failures) return "FAILURES";
		if (i > failed && line === labels?.title) return "__FAILED__";
		if (i > failed && line === labels?.self) return "self=<FAILED>";
		const source = outcomes.get(line);
		if (source && source <= i) return `!${source}`;
		const match = keep.has(i) && invocation.exec(line);
		if (!match) return line.replace(command, "exit=$1");
		const [, path, dir = "", name, output] = match;
		const stem = /^test_(\w+)\.py::test_$/.exec(path.slice(dir.length))?.[1];
		// :: copies through ::test_; ./x+ expands to <dir>test_x.py::test_x
		const id = prefix === path ? `::${name}` : selected ? selectedNode(path, name, prefix)
			: prefix && directory === dir && stem && name.startsWith(stem)
			? `./${stem}+${name.slice(stem.length)}` : path + name;
		prefix = path;
		directory = dir;
		return id + progressView(line, output);
	}), status, url);
	if (!compact) return fallback;
	if (fallback) {
		if (execution >= 0) diagnostic.add(execution);
		if (output >= 0) diagnostic.add(output);
		const timed = compact(diagnostic);
		return fits(timed) ? timed : fallback;
	}
	const withoutRepeats = new Set(platform);
	for (const index of platform) {
		const earlier = outcomes.get(lines[index]);
		if (earlier && earlier <= index && lines[index].startsWith("PASSED ")) withoutRepeats.delete(index);
	}
	const mentioned = new Set(withoutRepeats);
	for (const i of details) {
		if (!lines[i].match(/[A-Z][A-Z_]{3,}/g)?.some(key => query.includes(key))) continue;
		mentioned.add(i);
		if (details.has(i + 1)) mentioned.add(i + 1);
	}
	const candidates = [rich, mentioned, platform, withoutRepeats, keep];
	// A test's last printed result is more useful than optional platform metadata.
	for (const positions of candidates) {
		if (output >= 0 || (config >= 0 && positions.has(start + 1))) {
			const contextual = new Set(positions);
			if (output >= 0) contextual.add(output);
			if (config >= 0 && positions.has(start + 1)) contextual.add(config);
			const enriched = compact(contextual);
			if (fits(enriched)) return enriched;
		}
	}
	for (const positions of candidates) {
		const view = compact(positions);
		if (fits(view)) return view;
	}
}
