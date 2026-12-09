const chatBox = document.getElementById("chat-box");
const input = document.getElementById("user-input");
const sendBtn = document.getElementById("send-btn");
const toggleBtn = document.getElementById("symptoms-toggle");
const symptomsList = document.getElementById("symptoms-list");

toggleBtn.addEventListener("click", () => {
  const isHidden = symptomsList.classList.contains("hidden");
  symptomsList.classList.toggle("hidden");
  toggleBtn.textContent = isHidden ? "Hide supported symptoms" : "Show supported symptoms";
});

function appendMessage(text, who = "bot") {
  const div = document.createElement("div");
  div.className = `msg ${who}`;
  // allow **bold** outcome
  div.innerHTML = text.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
}

async function sendMessage() {
  const msg = (input.value || "").trim();
  if (!msg) return;
  appendMessage(msg, "user");
  input.value = "";
  sendBtn.disabled = true;

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ message: msg })
    });
    const data = await res.json();
    let reply = data.response || "⚠️ No response.";
    // Safety clamps for very long GPT replies
    if (reply.length > 400) {
      reply = reply.split(/[.!?]/).slice(0,2).join(". ") + ".";
    }
    // Friendly fallback if model returns a generic error text
    if (/couldn’t process|Model not loaded/i.test(reply)) {
      reply = "⚠️ I couldn’t process that. Please enter symptoms like: fever, cough, headache.";
    }
    appendMessage(reply, "bot");
  } catch (err) {
    appendMessage("⚠️ Network error. Please try again.", "bot");
    console.error(err);
  } finally {
    sendBtn.disabled = false;
  }
}

sendBtn.addEventListener("click", sendMessage);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendMessage();
});

// Initial hint
appendMessage("Hi! I’m <strong>Medi AI</strong>. Tell me your symptoms (e.g., fever, cough, headache) and I’ll suggest a likely condition. For general chat, just say hello!", "bot");
