const progress = /^(?:[\w./-]+\.py )?[.EFsxX]+ +\[ *\d+%\]$/;
const unsafe = /[\x00-\x08\x0b-\x1f\x7f-\x9f]|:\/\//;

export function pytestWindows(lines: readonly string[], keep: ReadonlySet<number>,
	render: (positions: ReadonlySet<number>) => string | undefined, query: string) {
	const start = lines.findIndex(line => /^=+ test session starts =+$/.test(line));
	if (start < 0) return;
	let selection = keep;
	let result: string | undefined;
	let attempts = 0;
	function add(rows: readonly number[]) {
		if (attempts >= 24 || !rows.some(i => !selection.has(i) && lines[i].trim())) return;
		if (rows.some(i => unsafe.test(lines[i]) && !/^-- Docs: https:\/\/docs\.pytest\.org\/[\w./-]+$/.test(lines[i]))) return;
		attempts++;
		const proposal = new Set([...selection, ...rows]);
		const body = render(proposal);
		if (body) {
			result = body;
			selection = proposal;
		}
	}
	const meta: number[] = [], counts: number[] = [], runs: number[] = [], titles: number[] = [];
	const passes: { index: number; score: number }[] = [];
	const terms = new Set(query.slice(0, 1200).toLowerCase().match(/[a-z]{4,}/g));
	for (let i = start + 1; i < lines.length; i++) {
		const line = lines[i];
		if (keep.has(i)) continue;
		if (/^(?:collecting .* )?collected \d+ items?\b/.test(line)) counts.push(i);
		else if (/^(?:platform .+ -- Python |rootdir: |configfile: |={3,} PASSES =+)/.test(line)) meta.push(i);
		else if (progress.test(line)) runs.push(i);
		else if (/^_{3,} .+ _{3,}$/.test(line)) titles.push(i);
		else if (/^PASSED [\w./-]+\.py::/.test(line)) {
			const words = line.slice(line.lastIndexOf("::") + 2).toLowerCase().split("_");
			const score = words.filter(word => word !== "test" && terms.has(word)).length;
			if (score) passes.push({ index: i, score });
		}
	}
	// Prefer the complete source excerpt when a window starts midway through a test.
	for (const i of titles) {
		let j = i + 1;
		while (j < lines.length && j - i <= 12 && !keep.has(j) && /^(?:\s|self = |$)/.test(lines[j])) j++;
		if (keep.has(j)) add(Array.from({ length: j - i }, (_, k) => i + k));
		add([i]);
	}
	add(counts);
	add(runs);
	add(runs.filter(i => / [.EFsxX]*[EF]/.test(lines[i]) || lines[i].endsWith("[100%]")));
	// A documentation link must not displace the report it refers to.
	add(lines.flatMap((line, i) => /^-- Docs: https:\/\/docs\.pytest\.org\//.test(line) ? [i] : []));
	add(meta);
	add(lines.flatMap((line, i) => /^(?:_ ){10,}$/.test(line) ? [i] : []));
	for (const pass of passes.sort((a, b) => b.score - a.score).slice(0, 12)) add([pass.index]);
	return result;
}
