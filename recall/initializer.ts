// A multi-fragment grep of Python code can be classified as a test transcript by
// the command alone. Keep the constructor and the exception/return contract.
// Adjacent x_width,y_width become x/y_width. Only single-word stems can share
// a suffix; the first underscore always starts the shared part.
function names(fields: readonly string[]) {
	const groups: string[] = [];
	for (let i = 0; i < fields.length;) {
		const start = i++;
		const split = fields[start].indexOf("_");
		if (split <= 0) {
			groups.push(fields[start]);
			continue;
		}
		const suffix = fields[start].slice(split);
		while (i < fields.length && fields[i].indexOf("_") > 0 && fields[i].slice(fields[i].indexOf("_")) === suffix) i++;
		groups.push(fields.slice(start, i).map(name => name.slice(0, -suffix.length)).join("/") + suffix);
	}
	return groups.join(" ");
}

const field = /^        self\.(\w+)(?:: list\[(\w+)\])? = (\[\]|\{\}|None)$/;
const option = /^            "(\w+)",$/;
const title = /^        # (\w+)$/;

function exceptionTail(lines: readonly string[], from: number) {
	for (let i = lines.length - 3; i > from; i--) {
		const message = /^        (\w+) = "([^"\\]+)"$/.exec(lines[i]);
		if (!message || !/^    except \w+:$/.test(lines[i - 1])) continue;
		const raise = /^        raise (\w+)\((\w+)\)$/.exec(lines[i + 1]);
		if (raise?.[2] === message[1] && /^    return \w+(?:\[\d+\])?$/.test(lines[i + 2])) {
			return `${i + 1} ${raise[1]}: ${message[2]}\n${lines[i + 2].trim()}`;
		}
	}
}

// In the brief form, '?' identifies the nullable constructor argument backing
// that list; "else" is its fallback. *suffix reuses the ordered dictionary
// fields of that suffix, only if they match the option run exactly.
function brief(out: readonly string[], param: string, tail: string) {
	const status = /^\[exit code (\d+)\]$/.exec(out[0]);
	const list = /^#(\w+)$/.exec(out.at(-2) ?? "");
	const key = `_${list?.[1].toLowerCase()}:`;
	if (!status || !list || !out.at(-1)?.startsWith(key)) return;
	const result = [`exit:${status[1]} __init__`, out[2].replace("?=", "=")];
	const groups = new Map<string, string>();
	let argument = false;
	let branch = false;
	for (let i = 3; i < out.length - 2; i++) {
		const line = out[i];
		if (line.startsWith("#") && out[i + 1].startsWith("[] ")) {
			const fields = out[++i].slice(3).split(" ").map(field => {
				if (!field.startsWith(`_${param}:`)) return field;
				argument = true;
				return field.replace(":", "?:");
			});
			result.push(`${line} ${fields.join(" ")}`);
		} else if (line.startsWith("{} ")) {
			for (const group of line.slice(3).split(" ")) {
				if (!group.includes("/")) continue;
				const suffix = group.slice(group.indexOf("_") + 1);
				groups.set(suffix, groups.has(suffix) ? "" : group);
			}
			result.push("{}" + line.slice(3));
		} else if (/^\w+=None$/.test(line)) {
			result.push(line);
		} else if (argument && line.startsWith(`${param}?set:`)) {
			result.push(`else ${line.split(":").slice(1).join(":")}`);
			branch = true;
		} else return;
	}
	if (!branch) return;
	const options = out[out.length - 1].slice(key.length, -1).split(" ").map(group => {
		const suffix = group.slice(group.indexOf("_") + 1);
		return groups.get(suffix) === group ? `*${suffix}` : group;
	});
	return [...result, `#${list[1]}:${options.join(" ")}…`, tail].join("\n");
}

// Canonical four-space Python only. The first assignment carries its absolute
// line. Each #section and conditional starts after one blank. A list's ellipsis
// denotes a source fragment boundary, never a made-up end to the option list.
export function initializer(lines: readonly string[], query: string, status: string, url: string, fits: (s: string) => boolean) {
	if (!/\b__init__\b|\bconstructor\b|생성자/i.test(query)) return;
	const signature = /^    def __init__\(self, (\w+)=None, \*\*kwargs\) -> None:$/.exec(lines[0]);
	if (!signature || !lines[1]?.startsWith('        """')) return;
	const param = signature[1];
	let i = lines.findIndex((line, j) => j > 0 && line.endsWith('"""')) + 1;
	if (i < 2 || lines[i++] !== "") return;
	const out = [status, `__init__(self,${param}=None,**kwargs)->None`];
	const fallback = /^        self\.(\w+) = kwargs\.get\("\1", "([\w.-]+)"\)$/.exec(lines[i]);
	if (!fallback) return;
	out.push(`${++i} ${fallback[1]}?=${fallback[2]}`);
	while (i < lines.length) {
		if (lines[i++] !== "") return;
		if (lines[i] === `        if ${param}:`) {
			if (lines[i + 1] !== `            self.${param} = ${param}` || lines[i + 2] !== "        else:") return;
			const other = /^            self\.(\w+): list\[(\w+)\] = \[\]$/.exec(lines[i + 3]);
			if (!other) return;
			out.push(`${param}?set:${other[1]}:${other[2]}[]`);
			i += 4;
			continue;
		}
		const heading = title.exec(lines[i++]);
		if (!heading) return;
		out.push(`#${heading[1]}`);
		const list = /^        self\.(\w+) = \[$/.exec(lines[i]);
		if (list) {
			i++;
			const values: string[] = [];
			for (let match = option.exec(lines[i]); match; match = option.exec(lines[i])) {
				values.push(match[1]);
				i++;
			}
			if (!values.length || lines[i] !== "--") return;
			out.push(`${list[1]}:${names(values)}…`);
			const tail = exceptionTail(lines, i);
			if (tail) {
				const both = [...out, tail, url].join("\n");
				if (fits(both)) return both;
				const compact = brief(out, param, tail);
				if (compact && fits(`${compact}\n${url}`)) return `${compact}\n${url}`;
			}
			return [...out, url].join("\n");
		}
		while (lines[i]) {
			const first = field.exec(lines[i]);
			if (!first) return;
			const kind = first[3];
			if (kind === "None" && !first[2]) {
				out.push(`${first[1]}=None`);
				i++;
				continue;
			}
			const fields: string[] = [];
			for (let match: RegExpExecArray | null = first; match?.[3] === kind; match = field.exec(lines[i])) {
				if ((kind === "[]") !== !!match[2] || kind === "None") return;
				fields.push(match[2] ? `${match[1]}:${match[2]}` : match[1]);
				i++;
			}
			out.push(`${kind} ${kind === "[]" ? fields.join(" ") : names(fields)}`);
		}
	}
}
