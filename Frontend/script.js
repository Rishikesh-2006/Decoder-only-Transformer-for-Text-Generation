// Chat logic for index.html. Talks to the backend:
//   POST /api/chat  { message }  ->  { reply, model }
// Same origin as the page (FastAPI serves Frontend/), so a relative URL is enough.
// If the frontend is opened separately (e.g. Live Server), set API_URL to "http://127.0.0.1:8000/api/chat".
const API_URL = "/api/chat";

const chatScroll = document.getElementById("chat-scroll");
const welcome = document.getElementById("welcome");
const messages = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");
const newChatBtn = document.getElementById("new-chat-btn");

let busy = false; // blocks sending while a reply is pending

// ---------- Rendering ----------
function addMessage(role, text, { loading = false } = {}) {
  const row = document.createElement("div");
  row.className = `message message-${role}`;

  const content = document.createElement("div");
  content.className = "message-content";
  if (loading) content.classList.add("message-loading");

  if (role === "ai") {
    const label = document.createElement("span");
    label.className = "message-label";
    label.textContent = "AI";
    content.appendChild(label);
    content.appendChild(document.createElement("br"));
  }

  const body = document.createElement("span");
  body.textContent = text; // textContent, never innerHTML: model output is untrusted
  content.appendChild(body);

  row.appendChild(content);
  messages.appendChild(row);
  scrollToBottom();
  return { row, body, content };
}

function scrollToBottom() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

function setBusy(state) {
  busy = state;
  sendBtn.disabled = state;
  input.disabled = state;
  if (!state) input.focus();
}

// ---------- Sending ----------
async function sendMessage() {
  const text = input.value.trim();
  if (!text || busy) return;

  welcome.classList.add("hidden");
  addMessage("user", text);
  input.value = "";
  autoResize();
  setBusy(true);

  const pending = addMessage("ai", "Thinking...", { loading: true });

  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });

    if (!res.ok) {
      throw new Error(res.status === 422 ? "Message was rejected (too long or empty)." : `Server error (${res.status}).`);
    }

    const data = await res.json();
    pending.content.classList.remove("message-loading");
    pending.body.textContent = data.reply || "(empty reply)";
  } catch (err) {
    pending.body.textContent =
      err instanceof TypeError ? "Could not reach the server. Is the backend running?" : err.message;
  } finally {
    setBusy(false);
    scrollToBottom();
  }
}

// ---------- Events ----------
form.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage();
});

// Enter sends, Shift+Enter makes a new line
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendMessage();
  }
});

// Grow the textarea with its content (CSS caps it at 200px)
function autoResize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 200) + "px";
}
input.addEventListener("input", autoResize);

newChatBtn.addEventListener("click", () => {
  if (busy) return;
  messages.innerHTML = "";
  welcome.classList.remove("hidden");
  input.value = "";
  autoResize();
  input.focus();
});
