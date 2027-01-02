"use client";

import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import library from "../../examples/chunks/library.json";
import { findPassages, splitDocument, type Passage } from "./reader";

const portable = process.env.NEXT_PUBLIC_PORTABLE === "1";
type Mode = "offline" | "neural" | "browser" | "file";
type Service = { mode: Mode; preview: Passage[] };
type Reply = { mode: Mode; answer: string | null; sources: Passage[] };
type Turn = Reply & { question: string };
type Chat = { turns: Turn[]; draft: string };

const collection: Service = {
  mode: "browser",
  preview: library.map(({ content, metadata }) => ({
    id: metadata.chunk_id, text: content, source: metadata.source,
  })),
};

const examples = [
  "研究室要提前多久預約？",
  "自習室幾點開放？",
  "借書證補辦要多少錢？",
];
const emptyChat = (): Chat => ({ turns: [], draft: "" });
const number = (index: number) => String(index + 1).padStart(2, "0");

function Arrow() {
  return (
    <svg aria-hidden="true" width="21" height="21" viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 12h17m-7-7 7 7-7 7" />
    </svg>
  );
}

function Evidence({ service, turn }: { service: Service | null; turn?: Turn }) {
  const rows = turn?.sources ?? service?.preview ?? [];
  return (
    <aside key={turn?.question} id="evidence" aria-label="文件原文" tabIndex={-1}>
      <div className="eyebrow">
        <span>{turn ? "EVIDENCE" : "COLLECTION"}</span>
        <span>{String(rows.length).padStart(2, "0")} 段</span>
      </div>
      <h2>{turn ? "檢索原文" : service?.mode === "file" ? "我的文件" : service?.mode === "neural" ? "文件來源" : "圖書館範例集"}</h2>
      <p className="aside-note">{turn ? turn.question : service?.mode === "file" ? "依文件順序編號，搜尋後可核對段落。" : service?.mode === "neural"
        ? "送出問題後，可在這裡核對相關段落。" : "以下為示範用的虛構館規。"}</p>
      {!rows.length && turn && <p>這次沒有找到相符的段落。</p>}
      <ol className="passages">
        {rows.map((row, i) => (
          <li key={i}>
            <div className="reference"><b>{number(i)}</b> {row.source}
              {row.id && <code>{row.id}</code>}
            </div>
            <p>{row.text}</p>
          </li>
        ))}
      </ol>
      <a href="#question" className="return">回到提問區 ↑</a>
    </aside>
  );
}

export default function Home() {
  const [backend, setBackend] = useState<Service | null>(portable ? collection : null);
  const [documentRows, setDocumentRows] = useState<Passage[] | null>(null);
  const service: Service | null = documentRows ? { mode: "file", preview: documentRows } : backend;
  const filePicker = useRef<HTMLInputElement>(null);
  const [issue, setIssue] = useState("");
  const [chats, setChats] = useState<Chat[]>([emptyChat()]);
  const [active, setActive] = useState(0);
  const [selected, setSelected] = useState(-1);
  const [pending, setPending] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const chat = chats[active];
  const offline = service?.mode !== "neural";

  function useCollection(rows: Passage[] | null) {
    setDocumentRows(rows);
    setChats([emptyChat()]);
    setActive(0);
    setSelected(-1);
    setIssue("");
  }

  async function readFile(file: File) {
    setPending(true);
    try {
      if (!/\.(txt|md)$/i.test(file.name) || file.size > 256 * 1024) {
        throw new Error("請選擇 256 KB 以內的 TXT 或 Markdown 文件。");
      }
      useCollection(splitDocument(file.name, await file.text()));
    } catch (error) {
      setIssue(error instanceof Error ? error.message : "檔案讀取失敗，請重新選擇。");
    } finally {
      setPending(false);
    }
  }

  async function connect() {
    setIssue("");
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error();
      setBackend(await response.json());
    } catch {
      setBackend(collection);
    }
  }

  useEffect(() => { if (!portable) void connect(); }, []);

  function replaceChat(updated: Chat) {
    setChats(current => current.map((item, i) => i === active ? updated : item));
  }

  function switchChat(index: number) {
    setActive(index);
    setSelected((chats[index]?.turns.length ?? 0) - 1);
    if (service) setIssue("");
    input.current?.focus();
  }

  function startChat() {
    if (!chat.turns.length && !chat.draft) {
      input.current?.focus();
      return;
    }
    setChats([...chats, emptyChat()]);
    switchChat(chats.length);
  }

  async function ask(text: string) {
    const question = text.trim();
    if (!service || pending || !question) return;
    setPending(true);
    setIssue("");
    replaceChat({ ...chat, draft: question });
    const history = chat.turns
      .filter(turn => turn.mode === "neural" && turn.answer)
      .slice(-4)
      .map(turn => ({ question: turn.question, answer: turn.answer?.slice(0, 4096) }));
    try {
      let result: Reply;
      if (service.mode === "browser" || service.mode === "file") {
        result = { mode: service.mode, answer: null, sources: findPassages(question, service.preview) };
      } else {
        const response = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, history: offline ? [] : history }),
        });
        if (!response.ok) throw new Error();
        result = await response.json();
        if (service.mode !== result.mode) throw new Error();
      }
      replaceChat({ draft: "", turns: [...chat.turns, { question, ...result }] });
      setSelected(chat.turns.length);
    } catch {
      setIssue("查詢失敗。已保留你的問題，請確認文件服務已啟動。");
    } finally {
      setPending(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void ask(chat.draft);
  }

  return (
    <>
      <header>
        <div className="brand">
          <span className="mark" aria-hidden="true"><i /><i /><i /></span>
          <strong>Folio</strong><span>書頁</span>
        </div>
        <nav aria-label="管理對話">
          <select aria-label="切換對話" value={active} disabled={pending}
            onChange={event => switchChat(Number(event.target.value))}>
            {chats.map((item, i) => (
              <option key={i} value={i}>
                {number(i)} ｜ {item.turns[0]?.question.slice(0, 18) || "新的對話"}
              </option>
            ))}
          </select>
          <button className="new" onClick={startChat} disabled={pending}>＋ 新對話</button>
        </nav>
      </header>
      <main>
        <section className="workspace" aria-label="提問區">
          <div className="eyebrow">
            <span className="section-label">DOCUMENT QA</span>
            <span className={service ? "mode on" : "mode"} role="status">
              {service ? service.mode === "file" ? "私人文件" : service.mode === "browser" ? "瀏覽器檢索" : offline ? "離線檢索" : "本機模型" : issue ? "尚未連線" : "連線中"}
            </span>
          </div>
          <h1>從文件裡<br />找到<span>線索。</span></h1>
          <p className="intro">{service
            ? offline ? "輸入關鍵字找出相關原文。示範模式直接摘錄文件，不會生成回答。"
              : "向本機模型提問，並對照它讀過的原文。"
            : "在這裡查詢文件，逐段核對每次檢索的結果。"}</p>
          <div className="collection">
            <input ref={filePicker} type="file" hidden accept=".txt,.md" onChange={e => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file) void readFile(file);
            }} />
            <button className="new" onClick={() => filePicker.current?.click()} disabled={pending}>
              {documentRows ? "更換文件" : "＋ 選擇文件"}
            </button>
            {documentRows && <button className="returnSample" disabled={pending}
              onClick={() => useCollection(null)}>移除並返回{backend?.mode === "neural" ? "模型" : "範例"}</button>}
            <small>{documentRows ? documentRows[0].source : "TXT / MD · 最大 256 KB"}　只在本頁讀取，切換文件會清空對話。</small>
          </div>
          <form onSubmit={submit}>
            <textarea id="question" ref={input} aria-label="輸入問題" maxLength={1000}
              placeholder={documentRows ? "輸入文件中的詞語…" : offline ? "閉館後在哪裡還書？" : "輸入想查詢的問題…"}
              value={chat.draft} disabled={pending}
              onChange={event => replaceChat({ ...chat, draft: event.target.value })}
              onKeyDown={event => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  void ask(chat.draft);
                }
              }} />
            <div className="controls">
              <span>{chat.draft.length} / 1000</span>
              <button className="primary" disabled={!service || pending || !chat.draft.trim()}>
                {pending ? "查詢中…" : offline ? "查詢原文" : "送出問題"} <Arrow />
              </button>
            </div>
          </form>
          {issue && <div className="issue" role="alert">
            <span>{issue}</span><button onClick={() => setIssue("")}>關閉</button>
          </div>}
          {!chat.turns.length && service && offline && !documentRows && (
            <div className="examples">
              <h3>試試這些問題</h3>
              {examples.map(example => <button key={example} onClick={() => ask(example)} disabled={pending}>
                {example}<Arrow />
              </button>)}
            </div>
          )}
          <div aria-live="polite" className="turns">
            {chat.turns.map((turn, i) => (
              <article key={i} className={selected === i ? "selected" : ""}>
                <h3>{turn.question}</h3>
                <small>{turn.mode === "neural" ? "模型回答" : "最相近的原文"}</small>
                <p>{turn.answer ?? turn.sources[0]?.text ?? "查無相符的段落，請換個關鍵字。"}</p>
                {turn.sources.length > 0 && <a href="#evidence" onClick={() => setSelected(i)}>
                  核對原文（{turn.sources.length}）<Arrow />
                </a>}
              </article>
            )).reverse()}
          </div>
        </section>
        <Evidence service={service} turn={chat.turns[selected]} />
      </main>
      <footer>Folio <span>重新整理會清空本頁對話。{service?.mode === "neural" && "本機模型另有檢索紀錄。"}</span></footer>
    </>
  );
}
