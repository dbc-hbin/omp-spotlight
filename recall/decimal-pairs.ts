const decimal = /^-?(?:0|[1-9]\d*)(?:\.\d+)?$/;

function pair(left: string, right: string): string {
	if (left === right) return left;
	// Leave a digit on both sides, even when one value prefixes the other.
	let n = 0;
	const limit = Math.min(left.length, right.length) - 1;
	while (n < limit && left[n] === right[n]) n++;
	if (n < 4 || n <= Math.max(left.indexOf("."), right.indexOf("."))) n = 0;
	return `${left.slice(0, n)}{${left.slice(n)}|${right.slice(n)}}`;
}

export function decimalPairs(index: string, left: string, right: string, visibleChars: number): string | undefined {
	const positions = /^E   \[index\]: \[(.+)\]$/.exec(index)?.[1]?.split(", ");
	if (!positions) return;
	const a = /^E   \[left\]:  \[(.+)\]$/.exec(left)?.[1]?.split(", ");
	const b = /^E   \[right\]: \[(.+)\]$/.exec(right)?.[1]?.split(", ");
	if (a?.length !== positions.length || b?.length !== positions.length) return;
	// Don't make a reader splice digits to recover a value that was already visible.
	const shown = (line: string) => line.length <= visibleChars ? positions.length :
		line.slice(0, visibleChars).split(",").length - 1;
	const preserve = Math.max(shown(left), shown(right));
	const rows = ["E   [index,left,right] common{left|right}; plain=same"];
	for (const [i, position] of positions.entries()) {
		const x = a[i];
		const y = b[i];
		if (position !== String(i) || !x || !y || !decimal.test(x) || !decimal.test(y)) return;
		rows.push(`${i}:${i < preserve && x !== y ? `{${x}|${y}}` : pair(x, y)}`);
	}
	return rows.join("\n");
}
