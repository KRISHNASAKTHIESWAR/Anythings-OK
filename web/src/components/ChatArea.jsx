import React, { useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import "./ChatArea.css";

export default function ChatArea({
  messages,
  input,
  setInput,
  onSend,
  onUpload,
  isLoading,
  sidebarOpen,
  onToggleSidebar,
}) {
  const bottomRef = useRef(null);
  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height =
        Math.min(textareaRef.current.scrollHeight, 200) + "px";
    }
  }, [input]);

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      onSend();
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      onUpload(file);
      e.target.value = "";
    }
  };

  const isEmpty = messages.length === 0;

  return (
    <div className="chat-area">
      {/* Top bar */}
      <div className="chat-topbar">
        {!sidebarOpen && (
          <button className="topbar-btn" onClick={onToggleSidebar} title="Open sidebar">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <line x1="3" y1="6" x2="21" y2="6" />
              <line x1="3" y1="12" x2="21" y2="12" />
              <line x1="3" y1="18" x2="21" y2="18" />
            </svg>
          </button>
        )}
      </div>

      {/* Messages */}
      <div className="chat-messages">
        {isEmpty ? (
          <div className="welcome">
            <div className="welcome-icon">
              <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="1.5">
                <path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z" />
              </svg>
            </div>
            <h1>How can I help you today?</h1>
            <p>Upload a document and ask me anything about it.</p>
          </div>
        ) : (
          <>
            {messages.map((msg, i) => (
              <div key={i} className={`message message-${msg.role}`}>
                {msg.role === "system" ? (
                  <SystemMessage msg={msg} />
                ) : msg.role === "user" ? (
                  <UserMessage msg={msg} />
                ) : (
                  <AssistantMessage msg={msg} />
                )}
              </div>
            ))}

            {isLoading && messages[messages.length - 1]?.role === "user" && (
              <div className="message message-assistant">
                <div className="assistant-row">
                  <div className="assistant-label">
                    <span className="label-name">ANYTHINGS OK</span>
                    <span className="label-badge">
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="var(--accent)" stroke="none">
                        <circle cx="12" cy="12" r="10" />
                        <path d="M9 12l2 2 4-4" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </span>
                  </div>
                  <div className="typing-dots">
                    <span /><span /><span />
                  </div>
                </div>
              </div>
            )}
          </>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input bar */}
      <div className={`chat-input-area ${isEmpty ? "input-centered" : ""}`}>
        <div className="input-box">
          <button
            className="input-icon-btn"
            onClick={() => fileInputRef.current?.click()}
            title="Upload document"
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <path d="M21.44 11.05l-9.19 9.19a6 6 0 01-8.49-8.49l9.19-9.19a4 4 0 015.66 5.66l-9.2 9.19a2 2 0 01-2.83-2.83l8.49-8.48" />
            </svg>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            onChange={handleFileChange}
            style={{ display: "none" }}
            accept=".pdf,.docx,.pptx,.epub,.html,.csv,.xlsx,.json,.ipynb,.txt,.png,.jpg,.jpeg,.webp,.wav,.mp3,.m4a,.flac"
          />
          <textarea
            ref={textareaRef}
            className="chat-textarea"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="What's in your mind?..."
            rows={1}
            disabled={isLoading}
          />
          <button
            className="send-btn"
            onClick={onSend}
            disabled={!input.trim() || isLoading}
            title="Send"
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
              <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
            </svg>
          </button>
        </div>
      </div>
    </div>
  );
}

/* Sub-components */

function UserMessage({ msg }) {
  return (
    <div className="user-row">
      <div className="user-avatar-sm">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round">
          <path d="M20 21v-2a4 4 0 00-4-4H8a4 4 0 00-4 4v2" />
          <circle cx="12" cy="7" r="4" />
        </svg>
      </div>
      <div className="user-text">{msg.content}</div>
      <button className="edit-msg-btn" title="Edit">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <path d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7" />
          <path d="M18.5 2.5a2.121 2.121 0 013 3L12 15l-4 1 1-4 9.5-9.5z" />
        </svg>
      </button>
    </div>
  );
}

function AssistantMessage({ msg }) {
  return (
    <div className="assistant-row">
      <div className="assistant-label">
        <span className="label-name">ANYTHINGS OK</span>
        <span className="label-badge">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="var(--accent)" stroke="none">
            <circle cx="12" cy="12" r="10" />
            <path d="M9 12l2 2 4-4" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </span>
      </div>
      <div className="assistant-content">
        <ReactMarkdown>{msg.content}</ReactMarkdown>
      </div>
      <div className="assistant-actions">
        <div className="actions-left">
          <button className="action-btn" title="Like">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <path d="M14 9V5a3 3 0 00-6 0v1l-3.89 5.07A1 1 0 005 13h4.28a1 1 0 01.97 1.24l-.8 3.51A1 1 0 0010.42 19L17 13h3a1 1 0 001-1V6a1 1 0 00-1-1h-2.72a2 2 0 01-1.14-.35L14 3" />
            </svg>
          </button>
          <span className="action-divider">|</span>
          <button className="action-btn" title="Dislike">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" style={{ transform: "rotate(180deg)" }}>
              <path d="M14 9V5a3 3 0 00-6 0v1l-3.89 5.07A1 1 0 005 13h4.28a1 1 0 01.97 1.24l-.8 3.51A1 1 0 0010.42 19L17 13h3a1 1 0 001-1V6a1 1 0 00-1-1h-2.72a2 2 0 01-1.14-.35L14 3" />
            </svg>
          </button>
          <span className="action-divider">|</span>
          <button className="action-btn" title="Copy">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <rect x="9" y="9" width="13" height="13" rx="2" />
              <path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1" />
            </svg>
          </button>
          <button className="action-btn" title="More">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
              <circle cx="12" cy="5" r="1.5" />
              <circle cx="12" cy="12" r="1.5" />
              <circle cx="12" cy="19" r="1.5" />
            </svg>
          </button>
        </div>
        <button className="regenerate-btn" title="Regenerate">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
            <polyline points="23 4 23 10 17 10" />
            <path d="M20.49 15a9 9 0 11-2.12-9.36L23 10" />
          </svg>
          Regenerate
        </button>
      </div>
    </div>
  );
}

function SystemMessage({ msg }) {
  const isDone = msg.status === "done";
  const isError = msg.status === "error";

  return (
    <div className="system-row">
      <div className={`system-pill ${isDone ? "pill-success" : isError ? "pill-error" : "pill-processing"}`}>
        {!msg.status && <span className="spinner" />}
        {isDone && (
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
            <polyline points="20 6 9 17 4 12" />
          </svg>
        )}
        {isError && (
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
            <line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />
          </svg>
        )}
        <span>{msg.content}</span>
      </div>
    </div>
  );
}
