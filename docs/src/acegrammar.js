// JavaScript port of yappu_fsm.rules.translate.AceGrammar (next-word prediction for the
// coding-rule language). Kept in sync by tests/test_js_port.py::test_js_grammar_matches_python.
const AG = (() => {
  const CODE_RE = /^[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?$/;
  function make(spec) {
    const { cond, conseq, concepts, codes, families, kinds, settings, encounters, chars, varNames } = spec;
    const tmpl = (stage) => (stage === "cond" ? cond : conseq);
    const pkey = (p) => [p.stage, p.tmpl, p.i, [...p.bound].sort().join(","), p.neg ? 1 : 0].join("|");
    const uniq = (ps) => { const seen = new Set(), out = []; for (const p of ps) { const k = pkey(p); if (!seen.has(k)) { seen.add(k); out.push(p); } } return out; };
    const P = (stage, t = -1, i = 0, bound = new Set(), neg = false) => ({ stage, tmpl: t, i, bound, neg });

    function slotWords(slot, bound) {
      switch (slot) {
        case "C": return concepts; case "K": return codes; case "F": return families;
        case "VN": return varNames.filter((v) => !bound.has(v)); case "VB": return [...bound].sort();
        case "KIND": return kinds; case "SET": return settings; case "ENC": return encounters; case "CH": return chars;
        default: return [slot];
      }
    }
    function accepts(slot, w, bound) {
      switch (slot) {
        case "C": return concepts.includes(w);
        case "K": return codes.length ? codes.includes(w) : CODE_RE.test(w);
        case "F": return families.length ? families.includes(w) : CODE_RE.test(w);
        case "VN": return /^[A-Z]$/.test(w) && !bound.has(w);
        case "VB": return bound.has(w);
        case "KIND": return kinds.includes(w); case "SET": return settings.includes(w);
        case "ENC": return encounters.includes(w); case "CH": return chars.includes(w);
        default: return w.toLowerCase() === slot;
      }
    }
    function open(stage, bound, neg = false) {
      const tm = tmpl(stage), out = [];
      tm.forEach((t, k) => {
        if (stage === "conseq" && neg && t[t.length - 1] === "assigned" && !t.includes("not")) return;
        out.push(P(stage, k, 0, bound, neg));
      });
      return out;
    }
    function step(frontier, w) {
      let out = [];
      const lw = w.toLowerCase();
      for (const p of frontier) {
        if (p.stage === "start") { if (lw === "if") out = out.concat(open("cond", p.bound)); }
        else if (p.stage === "after_cond") {
          if (lw === "and") out = out.concat(open("cond", p.bound, p.neg));
          else if (lw === "then") out = out.concat(open("conseq", p.bound, p.neg));
        } else if (p.stage === "after_conseq") {
          if (lw === "and") out = out.concat(open("conseq", p.bound, p.neg));
          else if (w === ".") out.push(P("end", -1, 0, p.bound));
        } else if (p.stage === "cond" || p.stage === "conseq") {
          const t = tmpl(p.stage)[p.tmpl], slot = t[p.i];
          if (!accepts(slot, w, p.bound)) continue;
          const bound = slot === "VN" ? new Set([...p.bound, w]) : p.bound;
          const neg = p.neg || (p.stage === "cond" && t[0] === "the" && t[1] === "code" && t[t.length - 2] === "not" && t[t.length - 1] === "assigned");
          if (p.i + 1 === t.length) out.push(P(p.stage === "cond" ? "after_cond" : "after_conseq", -1, 0, bound, neg));
          else out.push(P(p.stage, p.tmpl, p.i + 1, bound, p.neg));
        }
      }
      return uniq(out);
    }
    function frontier(words) { let f = [P("start")]; for (const w of words) { f = step(f, w); if (!f.length) break; } return f; }
    function viable(p) {
      if (["start", "after_cond", "after_conseq", "end"].includes(p.stage)) return true;
      let bound = new Set(p.bound);
      for (const slot of tmpl(p.stage)[p.tmpl].slice(p.i)) {
        if (slot === "VB" && !bound.size) return false;
        if (slot === "VN") bound.add("?");
        if (["C", "K", "F"].includes(slot) && !slotWords(slot, p.bound).length) return false;
      }
      return true;
    }
    function rawNext(f) {
      const out = [];
      for (const p of f) {
        if (p.stage === "start") out.push("If");
        else if (p.stage === "after_cond") out.push("and", "then");
        else if (p.stage === "after_conseq") out.push("and", ".");
        else if (p.stage === "cond" || p.stage === "conseq") out.push(...slotWords(tmpl(p.stage)[p.tmpl][p.i], p.bound));
      }
      return [...new Set(out)];
    }
    function nextWords(words) { const f = frontier(words); return rawNext(f).filter((w) => step(f, w).some(viable)); }
    function isComplete(words) { return frontier(words).some((p) => p.stage === "end"); }
    function wordsOf(s) {
      const t = s.trim().match(/[A-Za-z0-9][A-Za-z0-9.\-]*[A-Za-z0-9]|[A-Za-z0-9]|\./g) || [];
      if (t.length && t[t.length - 1] !== "." && t[t.length - 1].endsWith(".")) { t[t.length - 1] = t[t.length - 1].slice(0, -1); t.push("."); }
      return t;
    }
    return { nextWords, isComplete, wordsOf };
  }
  return { make };
})();
if (typeof module !== "undefined") module.exports = AG;
