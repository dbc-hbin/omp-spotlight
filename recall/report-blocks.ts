import { windowFormat } from "./window-format";

const banner = /^={3,} [^=]+ ={3,}$/;
const aggregate = /^[^\s\d].{0,120}?\s{2,}[+-]?\d+\.\d+(?:\s+[+-]?\d+\.\d+)+\s*$/;
const interval = /^-?\d+(?:\.\d+)?(?:\+|--?\d+(?:\.\d+)?)\s+\d+\s*$/;

// Never leave an aggregate without its column titles or a package list without
// its result. Ignore progress-only downloads and raw observations, not errors.
export function reportBlocks(lines: readonly string[], visible: ReadonlySet<number>, status: string, url: string,
	fits: (s: string) => boolean) {
	const install = lines.findIndex(line => /^Installing collected packages: [\w.+-]+(?:, [\w.+-]+)*$/.test(line));
	const keep = new Set<number>();
	const categories: number[] = [];
	let contextEnd = -1;
	if (install >= 0) {
		const result = lines[install + 1];
		if (!result?.startsWith("Successfully installed ") ||
			!result.slice("Successfully installed ".length).split(" ").every(name => /^[\w.-]+-\d[\w.+-]*$/.test(name))) return;
		const begin = lines.findIndex(line => line === "Traceback (most recent call last):");
		if (begin >= 0 && begin < install) {
			contextEnd = begin;
			for (let i = begin; i < install && !/^Collecting /.test(lines[i]); i++) keep.add(i);
		}
		for (let i = install; i < lines.length; i++) keep.add(i);
	} else {
		if (!banner.test(lines[0])) return;
		keep.add(0);
		let tables = 0;
		for (let i = 0; i < lines.length; i++) {
			if (!banner.test(lines[i])) continue;
			const start = i;
			let measures = 0;
			let bins = 0;
			while (lines[i + 1]?.trim() && !banner.test(lines[i + 1])) {
				const row = lines[++i];
				if (aggregate.test(row)) measures++;
				if (interval.test(row)) bins++;
			}
			if (measures < 2 && (bins < 2 || !/\bdtype: \w+$/.test(lines[i]))) {
				if (visible.has(start) && visible.has(start + 2) && /^\w+$/.test(lines[start + 1]) &&
					/^\S.*\s{2,}\d+$/.test(lines[start + 2]) && /\bdtype: \w+$/.test(lines[i])) categories.push(start);
				continue;
			}
			tables++;
			for (let j = start; j <= i; j++) keep.add(j);
		}
		if (!tables) return;
		const last = lines.findLastIndex(line => !!line.trim());
		if (last >= 0) keep.add(last);
	}
	for (const [i, line] of lines.entries()) {
		if (/^(?:ERROR|WARNING:|Failed |\S+(?:Error|Exception):|\[Command finished)/.test(line)) keep.add(i);
	}
	const format = windowFormat(lines, status, url);
	if (!format) return;
	if (contextEnd > 0) {
		const context = new Set(keep);
		for (let i = contextEnd - 1; i >= 0 && lines[i].trim(); i--) context.add(i);
		const rich = format(context);
		if (fits(rich)) return rich;
	}
	const body = format(keep);
	if (body && categories.length && !lines.some(line => /^(?:#|\w+:\w+$|[^,]+,[\d.]+,[\d.]+$)/.test(line))) {
		// Reclaim padding for the leading observation of a previously shown
		// category. The original header retains the width of each numeric row.
		const extra = new Set(keep);
		for (const start of categories) {
			extra.add(start).add(start + 1).add(start + 2);
		}
		const rows = format(extra).split("\n");
		let width = 0;
		for (const [i, line] of rows.entries()) {
			if (/^ +\w+  \w+$/.test(line)) width = line.length;
			const row = /^([^\s\d,].*?) {2,}(\d+\.\d+) {2}(\d+\.\d+)$/.exec(line);
			if (row && line.length === width && !row[1].includes(",")) {
				rows[i] = `${row[1]},${row[2]},${row[3]}`;
			} else {
				rows[i] = line.replace(/^=== (.+) ===$/, "#$1").replace(/^Name: (\w+), dtype: (\w+)$/, "$1:$2");
			}
		}
		const rich = rows.join("\n");
		if (fits(rich)) return rich;
	}
	return fits(body) ? body : undefined;
}
