import React, { useState } from 'react';
import { api } from '../api/client';
import { useApp } from '../state/AppContext';

export const AuthScreen: React.FC = () => {
  const { accountConfigured, allowRegistration, version, refreshAuth, toast } = useApp();
  const [mode, setMode] = useState<'login' | 'token' | 'register'>(
    accountConfigured ? 'login' : 'token',
  );
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [token, setToken] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [pendingNotice, setPendingNotice] = useState('');

  const switchMode = (next: 'login' | 'token' | 'register') => {
    setMode(next);
    setError('');
    setPendingNotice('');
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setPendingNotice('');
    if (mode === 'register' && confirmPassword && password !== confirmPassword) {
      setError('两次输入的密码不一致');
      return;
    }
    setBusy(true);
    try {
      if (mode === 'token') {
        await api.login({ token: token.trim() });
        await refreshAuth();
      } else if (mode === 'register') {
        const res = await api.register({
          username: username.trim(),
          password,
          displayName: displayName.trim() || undefined,
        });
        if (res.pendingApproval) {
          setPendingNotice('注册申请已提交，当前账号处于待审批状态，请联系管理员启用后登录。');
          toast('注册成功，请等待管理员审批', 'info');
          setPassword('');
          setConfirmPassword('');
          setMode('login');
        } else {
          await api.login({ username: username.trim(), password });
          await refreshAuth();
        }
      } else {
        await api.login({ username: username.trim(), password });
        await refreshAuth();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '操作失败，请检查账号或网络');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth-screen">
      <form className="auth-box" onSubmit={handleSubmit} data-testid="auth-form">
        <div className="auth-brand">
          <img
            src="/brand/favicon.svg"
            alt="VLLM-SM75-RT"
            width={64}
            height={64}
            className="auth-brand-logo"
          />
          <div className="auth-brand-title">
            <span>VLLM-SM75-RT</span>
            <span className="chip chip-accent mono">{version}</span>
          </div>
          <div className="muted" style={{ fontSize: 'var(--text-sm)' }}>
            Turing SM75 原生 Rust 推理控制台与工作台
          </div>
        </div>

        {(allowRegistration || !accountConfigured) && (
          <div className="seg-tabs" style={{ alignSelf: 'center' }}>
            {accountConfigured && (
              <button
                type="button"
                className={`seg-tab${mode === 'login' ? ' active' : ''}`}
                onClick={() => switchMode('login')}
              >
                账号登录
              </button>
            )}
            {!accountConfigured && (
              <button
                type="button"
                className={`seg-tab${mode === 'token' ? ' active' : ''}`}
                onClick={() => switchMode('token')}
              >
                启动令牌
              </button>
            )}
            {allowRegistration && (
              <button
                type="button"
                className={`seg-tab${mode === 'register' ? ' active' : ''}`}
                onClick={() => switchMode('register')}
              >
                注册账号
              </button>
            )}
          </div>
        )}

        {pendingNotice && (
          <div className="auth-notice" role="status" data-testid="auth-pending-notice">
            {pendingNotice}
          </div>
        )}

        {mode === 'token' ? (
          <label className="field">
            <span className="field-label">启动令牌</span>
            <input
              type="password"
              name="bootstrap-token"
              className="input input-lg mono"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="输入控制台初始化密钥"
              autoComplete="off"
              required
              autoFocus
            />
          </label>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <label className="field">
              <span className="field-label">用户名</span>
              <input
                type="text"
                name="username"
                className="input input-lg"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="输入用户名"
                autoComplete="username"
                required
                autoFocus
              />
            </label>
            {mode === 'register' && (
              <label className="field">
                <span className="field-label">显示名称（可选）</span>
                <input
                  type="text"
                  name="displayName"
                  className="input input-lg"
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  placeholder="用于在会话与工作区中展示"
                  autoComplete="name"
                />
              </label>
            )}
            <label className="field">
              <span className="field-label">密码</span>
              <input
                type="password"
                name="password"
                className="input input-lg"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="输入密码"
                autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
                required
              />
            </label>
            {mode === 'register' && (
              <label className="field">
                <span className="field-label">确认密码</span>
                <input
                  type="password"
                  name="confirmPassword"
                  className="input input-lg"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="再次输入密码"
                  autoComplete="new-password"
                  required
                />
              </label>
            )}
          </div>
        )}

        {error && (
          <div className="auth-error" role="alert">
            {error}
          </div>
        )}

        <button type="submit" className="btn btn-primary btn-lg" disabled={busy}>
          {busy ? '正在验证…' : mode === 'register' ? '提交注册' : '登录控制台'}
        </button>
      </form>
    </div>
  );
};
