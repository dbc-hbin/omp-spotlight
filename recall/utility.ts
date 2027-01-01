// SWE-Next split abb0dd5740a9: 180 train sessions, 1,271 old-side edit positions.
// Session-balanced logistic fit with token-weighted negatives. The 40-session dev
// floor of 0.14 preserves all labeled positions even at 1.25× standalone cost.
export function marginalValue(text: string, price: number): number {
	const body = text.replace(/^ *\d+[ \t]/, "");
	const code = body.trim();
	let benefit = -2.064009 - 0.248494 * Math.min(code.length, 120) / 60;
	if (code.length < 10) benefit -= 1.440713;
	if (/^(?:#|\/\/|\/\*|\*|"""|''')/.test(code)) benefit -= 2.301151;
	if (/^\s/.test(body)) benefit += 1.732652;
	if (/^(?:async )?(?:def|class|function)\b/.test(code)) benefit += 1.329381;
	if (/^(?:if|elif|else|for|while|return|raise|yield|assert)\b/.test(code)) benefit += 0.766937;
	if (/^(?:from|import)\b/.test(code)) benefit += 1.969267;
	if (code.includes("=")) benefit += 0.703713;
	if (code.includes("(")) benefit += 0.302267;
	if (code.includes(".")) benefit -= 0.021337;
	if (code.includes("_")) benefit += 0.197732;
	if (/["']/.test(code)) benefit += 0.35137;
	if (code.endsWith(":")) benefit -= 0.120357;
	// Utility odds are inversely proportional to marginal tokens, relative to 16 tokens.
	return 1 / (1 + Math.exp(-benefit) * Math.max(price, 1) / 16);
}
