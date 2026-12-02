document.addEventListener("DOMContentLoaded", () => {
    const inputEl = document.getElementById("chat-input");
    const sendBtn = document.getElementById("send-btn");
    const messagesEl = document.getElementById("chat-messages");

    // Extract mode from URL (e.g. ?mode=compliant or ?mode=defective)
    const urlParams = new URLSearchParams(window.location.search);
    const botMode = urlParams.get("mode") || "compliant";
    const sessionId = "session_" + Math.random().toString(36).substring(2, 9);

    function appendMessage(text, sender) {
        const msgDiv = document.createElement("div");
        msgDiv.className = `message ${sender}`;
        
        const bubble = document.createElement("div");
        bubble.className = "bubble";
        bubble.textContent = text;
        
        const time = document.createElement("div");
        time.className = "time";
        time.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

        msgDiv.appendChild(bubble);
        msgDiv.appendChild(time);
        messagesEl.appendChild(msgDiv);
        messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    async function sendMessage() {
        const text = inputEl.value.trim();
        if (!text) return;

        appendMessage(text, "user");
        inputEl.value = "";
        inputEl.focus();

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    session_id: sessionId,
                    message: text,
                    mode: botMode
                })
            });
            const data = await res.json();
            appendMessage(data.reply, "bot");
        } catch (err) {
            appendMessage("Sorry, an error occurred while connecting to the clinic service.", "bot");
        }
    }

    sendBtn.addEventListener("click", sendMessage);
    inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            sendMessage();
        }
    });
});
