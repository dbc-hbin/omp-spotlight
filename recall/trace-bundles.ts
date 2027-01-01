const unsafe = /:\/\/|[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]|^\s*\[exit code\b/u;
const frame = /^(?:  File ".+", line \d+|(?:\S+\.py|<frozen [^>]+>):\d+: in )/;
const exception = /^(?:E\s+)?(?:[\w.]+(?:Error|Exception)|SystemExit|KeyboardInterrupt)(?:: (.*)|$)/;

export function traceBundles(lines: readonly string[], keep: ReadonlySet<number>,
	render: (positions: ReadonlySet<number>) => string | undefined): string | undefined {
	function attempt(extra: ReadonlySet<number>) {
		let added = false;
		for (const i of extra) {
			if (keep.has(i)) continue;
			if (unsafe.test(lines[i].replaceAll("\t", ""))) return;
			if (lines[i].trim()) added = true;
		}
		if (added) return render(new Set([...keep, ...extra]));
	}

	const failures = lines.findIndex(line => /^={3,} FAILURES =+$/.test(line));
	if (failures >= 0) {
		const summary = lines.findIndex((line, i) => i > failures && /^={3,} .+ =+$/.test(line));
		if (summary < 0) return;
		const starts = lines.flatMap((line, i) =>
			i > failures && i < summary && /^_{3,} .+ _{3,}$/.test(line) ? [i] : []);
		if (starts.length < 2) return;
		starts.push(summary);
		const complete = new Set<number>();
		const distinct = new Set<number>();
		const seen = new Set<string>();
		const files = new Set<string>();
		for (let i = 1; i < starts.length; i++) {
			const start = starts[i - 1];
			const end = starts[i];
			const block = lines.slice(start, end);
			const call = block.findIndex(line => /^\S+\.py:\d+: *$/.test(line));
			if (call < 0 || !block.some(line => exception.test(line))) return;
			// Keep a full test source per distinct traceback in each file. Even
			// a duplicate gets its own location and complete stack, not just E.
			const file = block[call].replace(/:\d+: *$/, "");
			files.add(file);
			const key = [file, ...block.slice(call + 1)].join("\n");
			const from = seen.has(key) ? start + call : start;
			seen.add(key);
			for (let j = start; j < end; j++) {
				complete.add(j);
				if (j >= from) distinct.add(j);
			}
		}
		if (complete.size === distinct.size) return;
		const context = [failures];
		let afterFailure = -1;
		for (let i = 0; i < failures; i++) {
			if (/^={3,} test session starts =+$/.test(lines[i])) context.length = 1;
			if (/^(?:collecting \.\.\. )?collected \d+ items?\b/.test(lines[i])) context.push(i);
			const progress = /^(\S+\.py)\s+([.sFxXE]+)\s+\[\s*\d+%\]$/.exec(lines[i]);
			if (!progress) afterFailure = -1;
			else if (files.has(progress[1]) && /[FE]/.test(progress[2])) {
				for (let j = afterFailure < 0 ? i : afterFailure; j <= i; j++) context.push(j);
				afterFailure = i + 1;
			}
		}
		return attempt(new Set([...complete, ...context])) ?? attempt(new Set([...distinct, ...context])) ??
			attempt(complete) ?? attempt(distinct);
	}

	const runs: { frames: number[]; end: number }[] = [];
	const messages = new Set<string>();
	let frames: number[] = [];
	for (const [i, line] of lines.entries()) {
		if (frame.test(line)) frames.push(i);
		else if (frames.length && !/^(?:    |\t)/.test(line)) {
			const match = exception.exec(line);
			if (match) {
				runs.push({ frames, end: i });
				if (match[1]) messages.add(`Failed: ${match[1]}`);
			}
			frames = [];
		}
	}
	if (runs.length < 2) return;
	const reports = lines.flatMap((line, i) => messages.has(line) ? [i] : []);
	// Shorten every traceback at a frame boundary together. A deeper shared
	// stack can cost less than fragmented excerpts once references are encoded.
	for (const depth of [Infinity, 4, 3, 2, 1]) {
		const extra = new Set(reports);
		for (const run of runs) {
			const start = run.frames[Math.max(0, run.frames.length - depth)];
			if (/^Traceback(?: \(most recent call last\))?:$/.test(lines[start - 1])) extra.add(start - 1);
			for (let j = start; j <= run.end; j++) extra.add(j);
		}
		const result = attempt(extra);
		if (result) return result;
	}
}
