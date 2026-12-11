const composer = document.getElementById("composer");
const request = document.getElementById("request");
const send = document.getElementById("send");
const thread = document.getElementById("thread");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const numberFormat = new Intl.NumberFormat("ru-RU", { maximumSignificantDigits: 15 });
let waiting = false;

function isAtBottom() {
    return thread.scrollHeight - thread.clientHeight - thread.scrollTop < 36;
}

function scrollToLatest() {
    thread.scrollTop = thread.scrollHeight;
}

function updateComposer() {
    const followLatest = isAtBottom();
    request.style.height = "auto";
    request.style.height = request.scrollHeight + "px";
    send.disabled = waiting || !request.value.trim();
    if (followLatest) {
        scrollToLatest();
    }
}

function addMessage(text, kind) {
    const message = document.createElement("article");
    message.classList.add("message", "message-" + kind);
    message.setAttribute("aria-label", kind === "user" ? "Ты" : "LOCUSCALE");

    const content = document.createElement("p");
    content.textContent = text;
    message.appendChild(content);
    messages.appendChild(message);
    return { message, content };
}

function addTable(message, dataset) {
    const wrapper = document.createElement("div");
    wrapper.className = "data-table";
    const table = document.createElement("table");
    table.setAttribute("aria-label", "Исходные данные");
    const header = table.createTHead().insertRow();
    for (const column of dataset.columns) {
        const cell = document.createElement("th");
        cell.scope = "col";
        cell.textContent = column;
        header.appendChild(cell);
    }

    const body = table.createTBody();
    for (const [label, value] of dataset.rows) {
        const row = body.insertRow();
        row.insertCell().textContent = label;
        row.insertCell().textContent = numberFormat.format(value);
    }
    wrapper.appendChild(table);
    message.appendChild(wrapper);
}

composer.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = request.value.trim();
    if (waiting || !text) {
        return;
    }

    waiting = true;
    welcome.hidden = true;
    addMessage(text, "user");
    const reply = addMessage("Обрабатываю запрос…", "waiting");
    request.value = "";
    updateComposer();
    request.focus({ preventScroll: true });
    scrollToLatest();

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: text }),
        });
        if (!response.ok) {
            throw new Error("Ошибка сервера: " + response.status);
        }

        const data = await response.json();
        const followLatest = isAtBottom();
        reply.content.textContent = data.answer;
        if (data.table) {
            addTable(reply.message, data.table);
        }
        if (data.graph_url) {
            const frame = document.createElement("iframe");
            frame.src = data.graph_url;
            frame.title = data.answer;
            frame.className = "chat-graph";
            reply.message.classList.add("message-graph");
            reply.message.appendChild(frame);
        }
        if (followLatest) {
            scrollToLatest();
        }
    } catch (error) {
        reply.content.textContent = "Не удалось получить ответ от сервера.";
        console.error(error);
    } finally {
        reply.message.classList.remove("message-waiting");
        waiting = false;
        updateComposer();
    }
});

request.addEventListener("input", updateComposer);
request.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        composer.requestSubmit();
    }
});

for (const example of document.querySelectorAll(".example")) {
    example.addEventListener("click", () => {
        request.value = example.dataset.request || example.textContent.trim();
        composer.requestSubmit();
    });
}

updateComposer();
