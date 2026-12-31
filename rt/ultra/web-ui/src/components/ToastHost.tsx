import React from 'react';
import { X } from 'lucide-react';
import { useApp } from '../state/AppContext';

export const ToastHost: React.FC = () => {
  const { toasts, dismissToast } = useApp();
  if (toasts.length === 0) return null;

  return (
    <div className="toast-host" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast-item ${t.kind}`}>
          <span style={{ flex: 1 }}>{t.message}</span>
          <button
            type="button"
            className="btn btn-ghost btn-icon xs"
            onClick={() => dismissToast(t.id)}
            aria-label="关闭提示"
          >
            <X size={12} />
          </button>
        </div>
      ))}
    </div>
  );
};
