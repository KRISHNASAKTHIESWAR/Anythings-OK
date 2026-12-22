import React, { useEffect } from "react";
import "./Toast.css";

const ICONS = {
  info: "i",
  success: "\u2713",
  error: "\u2717",
  processing: "\u21BB",
};

export default function Toast({ toasts, removeToast }) {
  return (
    <div className="toast-container">
      {toasts.map((t) => (
        <ToastItem key={t.id} toast={t} onClose={() => removeToast(t.id)} />
      ))}
    </div>
  );
}

function ToastItem({ toast, onClose }) {
  useEffect(() => {
    if (toast.autoClose !== false) {
      const timer = setTimeout(onClose, toast.duration || 5000);
      return () => clearTimeout(timer);
    }
  }, [toast, onClose]);

  return (
    <div className={`toast toast-${toast.type || "info"}`}>
      <span className={`toast-icon ${toast.type === "processing" ? "spin" : ""}`}>
        {ICONS[toast.type] || ICONS.info}
      </span>
      <span className="toast-message">{toast.message}</span>
      <button className="toast-close" onClick={onClose}>
        &times;
      </button>
    </div>
  );
}
