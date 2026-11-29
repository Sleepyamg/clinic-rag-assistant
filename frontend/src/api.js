const BASE = "/api";

async function check(res) {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      /* not JSON */
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

export const getInfo = () => fetch(`${BASE}/info`).then(check);
export const listDocuments = () => fetch(`${BASE}/documents`).then(check);

export function uploadDocuments(files) {
  const form = new FormData();
  for (const f of files) form.append("files", f);
  return fetch(`${BASE}/documents`, { method: "POST", body: form }).then(check);
}

export const deleteDocument = (id) => fetch(`${BASE}/documents/${id}`, { method: "DELETE" }).then(check);

export const sendFeedback = (messageId, vote) =>
  fetch(`${BASE}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message_id: messageId, vote }),
  }).then(check);

/** Reads the Server-Sent Events stream from /api/chat and calls onEvent for each event. */
export async function streamChat(body, onEvent) {
  const res = await fetch(`${BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok || !res.body) await check(res);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of raw.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === "error") throw new Error(event.message);
        onEvent(event);
      }
    }
  }
}
