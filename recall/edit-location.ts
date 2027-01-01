import weights from "./edit-weights.json";

type View = { readonly path: string; readonly lines: readonly string[]; readonly search: boolean };
type Row = { last: number; reads: number; widest: number; body: string };
type FileState = { last: number; views: number; rows: Map<string, Row>; copies: Map<string, number> };
const numbered = /^ *(\d+)(?:[ \t](.*))?$/;
const identifiers = (s: string) => s.match(/[\p{L}_][\p{L}\p{N}_]{2,}/gu) ?? [];
const words = (s: string) => identifiers(s.toLowerCase());

function editFeatures(query: string, docs: readonly View[]): number[][][] {
	const files = new Map<string | number, FileState>();
	const mentions = new Map<string, number>(), locations = new Map<string, number>();
	const keys = new Set(words(query));
	const recent = (i = -1) => i < 0 ? 0 : 1 / (docs.length - i);
	function references(text: string, i: number) {
		for (const m of text.matchAll(/(?:^|[^\w.-])([\w.-]+\.\w+)(?::|["']?, line )(\d+)\b/g)) locations.set(`${m[1]}:${m[2]}`, i);
	}
	references(query, docs.length - 1);
	let active = -1;
	const views = docs.map(({ path, lines, search }, i) => {
		const header = lines.slice(0, 4).join("\n");
		const edited = /^The file (.+?) has been edited/m.exec(header);
		const name = edited?.[1] ?? /`cat -n` on (?:the file: )?(.+?):?$/m.exec(header)?.[1] ?? path;
		const file = files.get(name) ?? { last: -1, views: 0, rows: new Map<string, Row>(), copies: new Map<string, number>() };
		files.set(name || i, file);
		if (edited && !search) file.rows.clear();
		const first = search || edited ? -1 : lines.findIndex(line => numbered.test(line));
		const width = lines.length - first;
		if (first >= 0) {
			active = file.last = i;
			file.views++;
			for (const line of lines) {
				const m = numbered.exec(line);
				if (!m) continue;
				const prev = file.rows.get(m[1]);
				file.rows.set(m[1], { last: i, reads: (prev?.reads ?? 0) + 1, widest: Math.max(prev?.widest ?? 0, width), body: m[2]?.trim() ?? "" });
			}
		} else {
			for (let j = -1; j < lines.length; j++) {
				const text = j < 0 ? path : lines[j];
				references(text, i);
				for (const word of words(text)) mentions.set(word, i);
			}
		}
		return { file, first, width, base: name.slice(name.lastIndexOf("/") + 1) };
	});
	// Count source locations, not presentations: rereading a range is not duplication.
	for (const file of files.values()) for (const { body } of file.rows.values()) {
		file.copies.set(body, (file.copies.get(body) ?? 0) + 1);
	}
	return docs.map(({ lines, search }, i) => {
		const { file, first, width, base } = views[i];
		const named = words(base).some(w => keys.has(w));
		let anchor = -Infinity, definition = -Infinity;
		return lines.map((line, j) => {
			const m = numbered.exec(line), body = m?.[2]?.trim() ?? "";
			const row = m && first >= 0 ? file.rows.get(m[1]) : undefined;
			const indent = (m?.[2]?.length ?? 0) - (m?.[2]?.trimStart().length ?? 0);
			const decl = /^(?:async +)?(?:def|class|function|interface|type|fn) +([\w$]+)/.exec(body);
			let hits = 0, symbol = false, reference = 0;
			for (const id of identifiers(body)) {
				const key = id.toLowerCase();
				if (keys.has(key)) {
					hits++;
					if (/_|[a-z][A-Z]/.test(id) || id.length >= 8) symbol = true;
				}
				if (id.length >= 5 && !/^(?:return|import|class|function|false|const|except|raise)$/.test(key)) {
					reference = Math.max(reference, recent(mentions.get(key)));
				}
			}
			if (decl) definition = keys.has(decl[1].toLowerCase()) ? j : -Infinity;
			const lead = 1 / (1 + j - anchor);
			if (symbol) anchor = j;
			const offset = (j - first) / width;
			return [
				+search, +(first >= 0), +!!row, +(row?.last === i), +(file.copies.get(body) === 1),
				recent(i), +(i === active), recent(file.last), +(file.last === active && active >= 0), Math.log1p(file.views),
				Math.log1p(row?.reads ?? 0), row ? Math.log(row.widest / width) : 0, Math.log1p(width),
				offset, Math.abs(offset - 0.5), +(first >= 0 && j >= first && j - first < 4), +named,
				m ? recent(locations.get(`${base}:${m[1]}`)) : 0, reference, Math.log1p(hits), +symbol, lead,
				1 / (1 + (j - definition) / 10), +!!decl, +/^(?:from|import|require)\b/.test(body),
				+/^(?:if|elif|else|for|while|return|raise|except|throw|case)\b/.test(body), +/[^=!<>]=(?!=)/.test(body),
				+/^(?:#|\/\/|\/\*|\*|"""|''')/.test(body), +(body.length >= 8 && /[a-z_]{2}/i.test(body)),
				Math.log1p(indent), Math.log1p(body.length),
			];
		});
	});
}

// A balanced edit-vs-background logit, not a calibrated probability.
// Only a numbered, still-current source location can receive a new spot.
export function editLocations(query: string, docs: readonly View[], prior: readonly number[][]) {
	return editFeatures(query, docs).map((rows, i) => rows.map((features, j) => {
		const raw = features.reduce((sum, x, k) => sum + x * weights.coef[k], weights.bias);
		const p = Math.max(1e-7, Math.min(1 - 1e-7, prior[i][j]));
		const score = weights.mix * raw + (1 - weights.mix) * Math.log(p / (1 - p));
		const [, view, , current, unique] = features;
		const comment = features[27];
		return {
			retain: docs[i].search || !view || raw >= weights.protect,
			score: current && unique && !comment ? score : 0,
		};
	}));
}
