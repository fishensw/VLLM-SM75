import React, { useEffect, useId, useState } from 'react';
import { AlertTriangle, X } from 'lucide-react';

export interface ConfirmDialogProps {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  checkboxLabel?: string;
  checkboxChecked?: boolean;
  checkboxDefaultChecked?: boolean;
  onCheckboxChange?: (checked: boolean) => void;
  onConfirm: (checked?: boolean) => void;
  onCancel: () => void;
}

export const ConfirmDialog: React.FC<ConfirmDialogProps> = ({
  open,
  title,
  message,
  confirmLabel = '确认',
  cancelLabel = '取消',
  danger = false,
  busy = false,
  checkboxLabel,
  checkboxChecked,
  checkboxDefaultChecked = false,
  onCheckboxChange,
  onConfirm,
  onCancel,
}) => {
  const titleId = useId();
  const descId = useId();
  const [internalChecked, setInternalChecked] = useState(checkboxDefaultChecked);

  useEffect(() => {
    if (open) {
      setInternalChecked(checkboxDefaultChecked);
    }
  }, [open, checkboxDefaultChecked]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !busy) {
        onCancel();
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [open, busy, onCancel]);

  if (!open) return null;

  const isControlled = checkboxChecked !== undefined;
  const checked = isControlled ? checkboxChecked : internalChecked;

  const handleCheck = (next: boolean) => {
    if (!isControlled) setInternalChecked(next);
    onCheckboxChange?.(next);
  };

  return (
    <div
      className="modal-backdrop"
      onClick={() => {
        if (!busy) onCancel();
      }}
    >
      <div
        className="modal-card"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={descId}
        data-testid="confirm-dialog"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
            {danger && (
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  width: 30,
                  height: 30,
                  borderRadius: 'var(--r-sm)',
                  background: 'var(--danger-soft)',
                  color: 'var(--danger)',
                  flexShrink: 0,
                }}
              >
                <AlertTriangle size={16} />
              </span>
            )}
            <h2 id={titleId} className="modal-title ellipsis">
              {title}
            </h2>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-icon xs"
            disabled={busy}
            onClick={onCancel}
            aria-label="关闭对话框"
          >
            <X size={16} />
          </button>
        </div>

        <div id={descId} className="modal-body">
          <div>{message}</div>
          {checkboxLabel && (
            <label className="modal-checkbox-row">
              <input
                type="checkbox"
                checked={checked}
                disabled={busy}
                onChange={(e) => handleCheck(e.target.checked)}
              />
              <span>{checkboxLabel}</span>
            </label>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn" disabled={busy} onClick={onCancel}>
            {cancelLabel}
          </button>
          <button
            type="button"
            className={`btn ${danger ? 'btn-danger' : 'btn-primary'}`}
            disabled={busy}
            data-testid="confirm-dialog-submit"
            onClick={() => onConfirm(checkboxLabel ? checked : undefined)}
            autoFocus
          >
            {busy ? '处理中…' : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
};
