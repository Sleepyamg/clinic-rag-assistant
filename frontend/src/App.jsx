import { useEffect, useRef, useState } from "react";
import { deleteDocument, getInfo, listDocuments, sendFeedback, streamChat, uploadDocuments } from "./api";

const SUGGESTIONS = [
  "What are the opening hours on Friday?",
  "How much is a cardiology consultation?",
  "How should I prepare for a fasting blood test?",
  "ما هي شركات التأمين المقبولة؟",
  "ما هي سياسة إلغاء المواعيد؟",
];

function SourceChips({ sources }) {
  if (!sources?.length) return null;
  return (
    <div className="sources">
      {sources.map((s) => (
        <span className="chip" key={s.n} title={s.snippet}>
          <b>[{s.n}]</b> {s.filename}
          {s.section ? ` · ${s.section}` : ""}
          {s.page ? ` · p.${s.page}` : ""}
          <span className="score">{Math.round(s.score * 100)}%</span>
        </span>
      ))}
    </div>
  );
}

function Message({ msg, onVote }) {
  const isUser = msg.role === "user";
  return (
    <div className={`msg ${isUser ? "user" : "assistant"} ${msg.error ? "error" : ""}`}>
      <div className="bubble" dir="auto">
        {msg.content || (msg.streaming ? <span className="typing">Searching the clinic documents…</span> : "")}
        {msg.streaming && msg.content && <span className="cursor">▍</span>}
      </div>
      {!isUser && <SourceChips sources={msg.sources} />}
      {!isUser && !msg.streaming && msg.messageId && (
        <div className="meta">
          <button className={msg.vote === "up" ? "voted" : ""} onClick={() => onVote(msg, "up")} title="Helpful">👍</button>
          <button className={msg.vote === "down" ? "voted" : ""} onClick={() => onVote(msg, "down")} title="Not helpful">👎</button>
          {msg.latencyMs != null && <span>{(msg.latencyMs / 1000).toFixed(1)}s</span>}
          {msg.usage && (
            <span>
              {msg.usage.prompt_tokens} in / {msg.usage.completion_tokens} out tokens
              {msg.usage.tokens_per_second ? ` · ${msg.usage.tokens_per_second} tok/s` : ""}
            </span>
          )}
          {msg.answered === false && <span className="badge">not in documents</span>}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [info, setInfo] = useState(null);
  const [docs, setDocs] = useState([]);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [notice, setNotice] = useState("");
  const fileInput = useRef(null);
  const endRef = useRef(null);

  const refreshDocs = () => listDocuments().then(setDocs).catch((e) => setNotice(e.message));

  useEffect(() => {
    getInfo().then(setInfo).catch(() => {});
    refreshDocs();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const updateLast = (fn) =>
    setMessages((prev) => {
      const copy = [...prev];
      copy[copy.length - 1] = fn(copy[copy.length - 1]);
      return copy;
    });

  async function ask(text) {
    const question = text.trim();
    if (!question || busy) return;
    const history = messages.filter((m) => !m.error && m.content).map((m) => ({ role: m.role, content: m.content }));
    setMessages((prev) => [
      ...prev,
      { role: "user", content: question },
      { role: "assistant", content: "", sources: [], streaming: true },
    ]);
    setInput("");
    setBusy(true);
    try {
      await streamChat({ question, history }, (ev) => {
        if (ev.type === "sources") updateLast((m) => ({ ...m, sources: ev.sources }));
        else if (ev.type === "token") updateLast((m) => ({ ...m, content: m.content + ev.text }));
        else if (ev.type === "done")
          updateLast((m) => ({
            ...m,
            streaming: false,
            messageId: ev.message_id,
            usage: ev.usage,
            latencyMs: ev.latency_ms,
            answered: ev.answered,
          }));
      });
    } catch (e) {
      updateLast((m) => ({ ...m, error: true, content: m.content || `Something went wrong: ${e.message}` }));
    } finally {
      updateLast((m) => ({ ...m, streaming: false }));
      setBusy(false);
    }
  }

  async function vote(msg, value) {
    try {
      await sendFeedback(msg.messageId, value);
      setMessages((prev) => prev.map((m) => (m === msg ? { ...m, vote: value } : m)));
    } catch (e) {
      setNotice(e.message);
    }
  }

  async function onFiles(fileList) {
    if (!fileList?.length) return;
    setUploading(true);
    setNotice("Indexing… (embedding runs on the CPU, large files take a while)");
    try {
      const { results } = await uploadDocuments([...fileList]);
      setNotice(
        results
          .map((r) => (r.status === "error" ? `✗ ${r.filename}: ${r.error}` : `✓ ${r.filename} (${r.status}, ${r.num_chunks} chunks)`))
          .join("\n")
      );
      refreshDocs();
    } catch (e) {
      setNotice(e.message);
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function removeDoc(doc) {
    if (!confirm(`Remove "${doc.filename}" from the knowledge base?`)) return;
    try {
      await deleteDocument(doc.id);
      refreshDocs();
    } catch (e) {
      setNotice(e.message);
    }
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="logo">✚</div>
          <div>
            <h1>{info?.clinic_name || "Clinic"} Assistant</h1>
            <p>Answers from the clinic's own documents</p>
          </div>
        </div>

        <button className="upload" disabled={uploading} onClick={() => fileInput.current?.click()}>
          {uploading ? "Indexing…" : "Upload documents"}
        </button>
        <input
          ref={fileInput}
          type="file"
          multiple
          hidden
          accept={(info?.supported_extensions || [".pdf", ".docx", ".md", ".txt"]).join(",")}
          onChange={(e) => onFiles(e.target.files)}
        />
        {notice && (
          <pre className="notice" onClick={() => setNotice("")} title="Click to dismiss">
            {notice}
          </pre>
        )}

        <h2>Knowledge base ({docs.length})</h2>
        <ul className="docs">
          {docs.map((d) => (
            <li key={d.id}>
              <div>
                <span className="docname">{d.filename}</span>
                <span className="docmeta">{d.num_chunks} chunks</span>
              </div>
              <button onClick={() => removeDoc(d)} title="Remove">×</button>
            </li>
          ))}
          {!docs.length && <li className="empty">No documents yet. Upload some, or run the seed command.</li>}
        </ul>

        {info && (
          <footer>
            {info.llm_model} · {info.context_window.toLocaleString()} ctx · top {info.top_k}
          </footer>
        )}
      </aside>

      <main className="chat">
        <div className="messages">
          {!messages.length && (
            <div className="welcome">
              <h2>How can I help? · كيف يمكنني مساعدتك؟</h2>
              <p>Ask about doctors, schedules, prices, insurance, bookings or test preparation.</p>
              <p className="disclaimer">This assistant does not give medical advice. In an emergency call 123.</p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} dir="auto" onClick={() => ask(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) => (
            <Message key={i} msg={m} onVote={vote} />
          ))}
          <div ref={endRef} />
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            ask(input);
          }}
        >
          <textarea
            dir="auto"
            rows={1}
            value={input}
            placeholder="Ask a question… · اكتب سؤالك…"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                ask(input);
              }
            }}
          />
          <button type="submit" disabled={busy || !input.trim()}>
            {busy ? "…" : "Send"}
          </button>
        </form>
      </main>
    </div>
  );
}
