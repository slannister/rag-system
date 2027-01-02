export type Passage = { id: string; source: string; text: string };

export function splitDocument(name: string, text: string): Passage[] {
  const parts: string[] = [];
  if (text.includes('\0') || text.includes('\uFFFD')) {
    throw new Error("請使用 UTF-8 編碼的純文字文件。");
  }
  for (const line of text.split(/[\r\n]+/)) {
    const words = Array.from(line.trim());
    for (let i = 0; i < words.length; i += 360) {
      parts.push(words.slice(i, i + 360).join(""));
      if (parts.length > 1500) throw new Error("段落太多，請選擇較短的文章。");
    }
  }
  if (!parts.length) throw new Error("文件沒有文字，請選擇其他檔案。");
  return parts.map((text, i) => ({ text, id: '§' + (i + 1), source: name }));
}

function terms(text: string) {
  const result = new Set<string>();
  const normalized = text.normalize("NFKC").toLowerCase();
  for (const token of normalized.match(/[\p{Script=Han}]+|[\p{L}\d]+/gu) ?? []) {
    if (!/\p{Script=Han}/u.test(token) || token.length === 1) {
      result.add(token);
    } else {
      for (let i = 0; i < token.length - 1; i++) result.add(token.slice(i, i + 2));
    }
  }
  return result;
}

export function findPassages(question: string, rows: Passage[]): Passage[] {
  const wanted = terms(question);
  return rows.map(row => {
    const tokens = terms(row.text);
    let hits = 0;
    for (const word of tokens) if (wanted.has(word)) hits++;
    return { row, score: hits / Math.sqrt(tokens.size || 1) };
  }).filter(item => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 3).map(item => item.row);
}
