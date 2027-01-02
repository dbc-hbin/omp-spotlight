// Concept matches complement exact identifier overlap. Match Korean stems before particles.
const aliases = new Map<string, string>();
const korean = new Map<string, string>();
for (const group of [
	"limit cap maximum max upper threshold 한도 상한 최대 제한 임계", "min minimum lower 최소 하한",
	"size length len 크기 길이", "count number num amount 개수 횟수 수량", "byte bytes kb mb kib mib 바이트 용량",
	"char chars character characters 문자 글자", "line lines row rows 라인 줄", "time duration interval 시간 주기",
	"second seconds sec secs", "ms milliseconds millis 밀리초", "timeout deadline 타임아웃 제한시간",
	"ttl expiration expiry 만료", "delay wait sleep backoff 지연", "retry retries attempt attempts 재시도 시도",
	"batch chunk 배치 묶음", "window range 윈도우 범위", "buffer 버퍼", "cache 캐시", "port 포트",
	"worker workers thread threads 워커 스레드", "queue pending 대기열", "token tokens 토큰",
	"input 입력", "output 출력 결과", "request requests 요청", "response responses 응답", "error fail failure 오류 실패",
	"read load 읽 로드", "write save 저장 쓰기", "file files path 파일 경로", "default fallback 기본 초기",
	"config settings option 설정 옵션", "env environ getenv 환경변수", "trim truncate cut 자르 잘리 생략",
]) {
	const terms = group.split(" ");
	for (const term of terms) (/^[a-z]/.test(term) ? aliases : korean).set(term, terms[0]);
}
const stop = new Set("the is are can be do does it how what where which why for this that of to a an and or if when as from in at by on set value find get use used code show defined".split(" "));
const quantities = new Set("limit min size count byte char line time second ms timeout ttl delay retry batch window port".split(" "));

function words(text: string) {
	const split = text.replace(/(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])/g, " ");
	return new Set(split.toLowerCase().match(/[a-z]+|\d+/g)?.filter(token => !stop.has(token)));
}

type Intent = {
	readonly raw: ReadonlySet<string>;
	readonly terms: ReadonlySet<string>;
	readonly quantity: boolean;
	readonly value: boolean;
};

function intent(query: string): Intent {
	const raw = words(query);
	const terms = new Set(Array.from(raw, t => aliases.get(t) ?? t));
	for (const [stem, concept] of korean) if (query.includes(stem)) terms.add(concept);
	if (/(?<!밀리)초(?!기)/.test(query)) terms.add("second");
	if (/대기(?!열)/.test(query)) terms.add("delay");
	const quantity = /몇|얼마|단위|\bhow (?:many|much)\b/i.test(query) || [...terms].some(t => quantities.has(t));
	const value = quantity || /값|설정|상수|기본|\b(?:constant|value|configured|default|setting)\b/i.test(query);
	return { raw, terms, quantity, value };
}

function features(path: string, body: string, q: Intent) {
	const code = body.trim().split(/#|\/\//, 1)[0];
	const tokens = words(code);
	const terms = new Set(Array.from(tokens, t => aliases.get(t) ?? t));
	const shared = [...terms].filter(t => q.terms.has(t));
	const match = Math.min(4, shared.length) / 4;
	const number = +/\b(?:\d[\d_]*|0x[\da-f]+)\b/i.test(code);
	const constant = +/\b[A-Z][A-Z0-9_]{2,}\b/.test(code);
	const assign = +/(?<![!<>=])=(?!=|>)|:\s*(?=[\d"'])/.test(code);
	const bound = +/[<>]=?|\b(?:min|max|clamp)\s*\(/.test(code);
	const fallback = +/\b(?:default|getenv|get|or|fallback|unwrap_or)\b|\?\?|\|\|/i.test(code);
	return [
		match, shared.length / Math.max(1, q.terms.size), shared.length / Math.max(1, terms.size),
		Math.min(4, [...tokens].filter(t => q.raw.has(t)).length) / 4,
		+shared.some(t => quantities.has(t)), +shared.some(t => /^\d/.test(t)),
		+[...words(path)].some(t => q.terms.has(aliases.get(t) ?? t)),
		number, constant, assign, bound, fallback, +/['"]|\b(?:true|false|null|none)\b/i.test(code),
		+/^(?:if|elif|while|case|when|unless|assert)\b/i.test(code), +/^(?:return|yield|raise|throw)\b/.test(code),
		+/^(?:def|class|func|function|import|from|using|package)\b/.test(code),
		+/[+*/%]|\s-\s/.test(code), +/==|!=|&&|\|\|/.test(code), +!tokens.size, Math.min(code.length, 100) / 100,
		number * assign, number * bound, number * fallback, assign * constant,
		match * number, match * assign, match * bound, match * constant, match * +q.quantity,
		+q.quantity * number, +q.quantity * bound, +q.value * assign, +q.value * constant,
	] as const;
}

// MLX pairwise logistic fit on 184 multilingual + 288 synthetic settings requests
// (train.py corpus/synthetic, seed 731953). Per positive: 60% hardest four, 40% all.
// Model JSON SHA-256 bd765f8a349db5d3601ce4af0e33bd4277d8a9b3cacf6857ddbbf42e77ede214.
const weights = [
	0.706592, 0.262202, 0.216182, 0.569224, -0.060558, -0.091421, 0.330918,
	-0.03344, 0.012419, 0.137345, 0.138564, 0.010321, -0.00187,
	0.396478, 0.332607, -1.040617, 0.109528, 0.430863, -1.457988, -0.003582,
	0.142182, 0.227884, 0.12879, 0.00763, 2.7968, 1.023605, 1.251176,
	1.140933, 2.120596, 0.521707, -0.089019, 0.110672, -0.351222,
] as const;

export function recoveryOrder(lines: readonly string[], query: string, heat: string, visible: ReadonlySet<number>): number[] {
	// Only a peak-heat match or a requested key definition can spend the savings
	// from repeated paths. Reject other rows before tokenizing and scoring them.
	const keys = /\b(?:config(?:uration)?|settings?|preference|option)\s+keys?\b|(?:설정|옵션|환경)\s*키/i.test(query);
	const definition = /(?:^|\s)[\w$]+\s*(?::\s*[\w.]+\s*)?=\s*["'][\w-]+(?:\.[\w-]+)+["']/;
	let q: Intent | undefined;
	const hidden: { readonly index: number; readonly score: number; readonly key: boolean }[] = [];
	for (const [index, line] of lines.entries()) {
		if (visible.has(index)) continue;
		const key = keys && definition.test(line);
		if (!key && heat[index] !== "9") continue;
		const record = /^((?:[A-Za-z]:[\\/])?[^:\r\n]+):[1-9]\d*:/.exec(line);
		if (!record || !/[^\s\d]/.test(record[1])) continue;
		const row = features(record[1], line.slice(record[0].length), q ??= intent(query));
		const residual = weights.reduce<number>((sum, w, j) => sum + w * row[j], 0);
		const digit = heat.charCodeAt(index) - 48;
		const base = digit >= 0 && digit <= 9 ? digit : 0;
		// Only the blend was selected on cached multilingual dev heat, not a training feature.
		hidden.push({ index, score: base + 2 * residual, key });
	}
	return hidden.sort((a, b) => Number(b.key) - Number(a.key) || b.score - a.score).map(row => row.index);
}
