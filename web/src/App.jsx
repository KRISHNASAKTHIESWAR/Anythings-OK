import React, { useState, useEffect, useCallback, useRef } from "react";
import Sidebar from "./components/Sidebar";
import ChatArea from "./components/ChatArea";
import Toast from "./components/Toast";
import "./App.css";

const API = "/api";
const STORAGE_KEY = "anythingsok_chats";
const SIDEBAR_KEY = "anythingsok_sidebar";

let toastId = 0;

function loadChats() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch { /* ignore */ }
  return [{ id: 1, title: "New chat", messages: [] }];
}

function loadSidebar() {
  try {
    const raw = localStorage.getItem(SIDEBAR_KEY);
    if (raw !== null) return JSON.parse(raw);
  } catch { /* ignore */ }
  return true;
}

export default function App() {
  const [chats, setChats] = useState(() => loadChats());
  const [activeChatId, setActiveChatId] = useState(() => {
    const loaded = loadChats();
    return loaded[0]?.id || 1;
  });
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [toasts, setToasts] = useState([]);
  const [sidebarOpen, setSidebarOpen] = useState(() => loadSidebar());
  const pollRef = useRef(null);
  const chatIdCounter = useRef(() => {
    const loaded = loadChats();
    return loaded.reduce((max, c) => Math.max(max, c.id), 0);
  });

  // Initialize counter properly
  useEffect(() => {
    const maxId = chats.reduce((max, c) => Math.max(max, c.id), 0);
    chatIdCounter.current = maxId;
  }, []);

  // Persist chats to localStorage
  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
  }, [chats]);

  // Persist sidebar state
  useEffect(() => {
    localStorage.setItem(SIDEBAR_KEY, JSON.stringify(sidebarOpen));
  }, [sidebarOpen]);

  const activeChat = chats.find((c) => c.id === activeChatId) || chats[0];
  const messages = activeChat?.messages || [];

  const setMessages = useCallback(
    (updater) => {
      setChats((prev) =>
        prev.map((c) =>
          c.id === activeChatId
            ? { ...c, messages: typeof updater === "function" ? updater(c.messages) : updater }
            : c
        )
      );
    },
    [activeChatId]
  );

  // Toast helpers
  const addToast = useCallback((message, type = "info", opts = {}) => {
    const id = ++toastId;
    setToasts((prev) => [...prev, { id, message, type, ...opts }]);
    return id;
  }, []);

  const removeToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const updateToast = useCallback((id, updates) => {
    setToasts((prev) =>
      prev.map((t) => (t.id === id ? { ...t, ...updates } : t))
    );
  }, []);

  // Upload document
  const handleUpload = useCallback(
    async (file) => {
      const tid = addToast(`Sending "${file.name}"...`, "info", {
        autoClose: false,
      });

      setMessages((prev) => [
        ...prev,
        { role: "system", content: `Uploading "${file.name}"...`, type: "upload" },
      ]);

      try {
        const form = new FormData();
        form.append("file", file);

        const res = await fetch(`${API}/upload`, { method: "POST", body: form });
        if (!res.ok) throw new Error("Upload failed");

        const { job_id, filename } = await res.json();
        updateToast(tid, {
          message: `Processing "${filename}"...`,
          type: "processing",
        });

        setMessages((prev) =>
          prev.map((m) =>
            m.type === "upload" && m.content.includes(file.name)
              ? { ...m, content: `Processing "${filename}"...` }
              : m
          )
        );

        const poll = setInterval(async () => {
          try {
            const jr = await fetch(`${API}/jobs/${job_id}`);
            if (!jr.ok) return;
            const job = await jr.json();

            if (job.status === "done") {
              clearInterval(poll);
              updateToast(tid, {
                message: `Done processing "${filename}". You can interact now!`,
                type: "success",
                autoClose: true,
                duration: 6000,
              });
              setMessages((prev) =>
                prev.map((m) =>
                  m.type === "upload" && m.content.includes(filename)
                    ? { ...m, content: `"${filename}" is ready. You can ask questions now!`, status: "done" }
                    : m
                )
              );
              setChats((prev) =>
                prev.map((c) =>
                  c.id === activeChatId && c.title === "New chat"
                    ? { ...c, title: filename }
                    : c
                )
              );
            } else if (job.status === "error") {
              clearInterval(poll);
              updateToast(tid, {
                message: `Error: ${job.error}`,
                type: "error",
                autoClose: true,
                duration: 8000,
              });
              setMessages((prev) =>
                prev.map((m) =>
                  m.type === "upload" && m.content.includes(filename)
                    ? { ...m, content: `Error processing "${filename}": ${job.error}`, status: "error" }
                    : m
                )
              );
            }
          } catch {
            /* ignore */
          }
        }, 2000);

        pollRef.current = poll;
      } catch (err) {
        updateToast(tid, {
          message: `Upload failed: ${err.message}`,
          type: "error",
          autoClose: true,
          duration: 5000,
        });
      }
    },
    [addToast, updateToast, setMessages, activeChatId]
  );

  // Send chat message
  const handleSend = useCallback(async () => {
    const text = input.trim();
    if (!text || isLoading) return;

    setMessages((prev) => [...prev, { role: "user", content: text }]);
    setInput("");
    setIsLoading(true);

    if (messages.filter((m) => m.role === "user").length === 0) {
      setChats((prev) =>
        prev.map((c) =>
          c.id === activeChatId && (c.title === "New chat" || !c.title)
            ? { ...c, title: text.slice(0, 40) + (text.length > 40 ? "..." : "") }
            : c
        )
      );
    }

    try {
      const res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });

      if (!res.ok) throw new Error("Chat request failed");

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let content = "";

      setMessages((prev) => [...prev, { role: "assistant", content: "" }]);

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        content += decoder.decode(value, { stream: true });
        const snapshot = content;
        setMessages((prev) => {
          const updated = [...prev];
          updated[updated.length - 1] = { role: "assistant", content: snapshot };
          return updated;
        });
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Error: ${err.message}. Is the backend running?` },
      ]);
    } finally {
      setIsLoading(false);
    }
  }, [input, isLoading, messages, activeChatId, setMessages]);

  // New chat
  const handleNewChat = useCallback(() => {
    const id = ++chatIdCounter.current;
    setChats((prev) => [{ id, title: "New chat", messages: [] }, ...prev]);
    setActiveChatId(id);
    setInput("");
  }, []);

  // Switch chat
  const handleSelectChat = useCallback((id) => {
    setActiveChatId(id);
    setInput("");
  }, []);

  // Delete chat
  const handleDeleteChat = useCallback(
    (id) => {
      setChats((prev) => {
        const filtered = prev.filter((c) => c.id !== id);
        if (filtered.length === 0) {
          const newId = ++chatIdCounter.current;
          return [{ id: newId, title: "New chat", messages: [] }];
        }
        return filtered;
      });
      if (activeChatId === id) {
        setChats((prev) => {
          setActiveChatId(prev[0].id);
          return prev;
        });
      }
    },
    [activeChatId]
  );

  // Clear all chats
  const handleClearAll = useCallback(() => {
    const newId = ++chatIdCounter.current;
    setChats([{ id: newId, title: "New chat", messages: [] }]);
    setActiveChatId(newId);
  }, []);

  return (
    <div className="app">
      <div className={`sidebar-wrapper ${sidebarOpen ? "open" : "closed"}`}>
        <Sidebar
          chats={chats}
          activeChatId={activeChatId}
          onSelectChat={handleSelectChat}
          onNewChat={handleNewChat}
          onDeleteChat={handleDeleteChat}
          onClearAll={handleClearAll}
          onClose={() => setSidebarOpen(false)}
        />
      </div>
      <ChatArea
        messages={messages}
        input={input}
        setInput={setInput}
        onSend={handleSend}
        onUpload={handleUpload}
        isLoading={isLoading}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((p) => !p)}
      />
      <Toast toasts={toasts} removeToast={removeToast} />
    </div>
  );
}
