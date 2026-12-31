import React from 'react';
import { createRoot } from 'react-dom/client';
import './styles/tokens.css';
import './styles/base.css';
import './styles/components.css';
import { App } from './App';
import { AppProvider } from './state/AppContext';

const rootEl = document.getElementById('root');
if (!rootEl) {
  throw new Error('Root element #root missing');
}

createRoot(rootEl).render(
  <React.StrictMode>
    <AppProvider>
      <App />
    </AppProvider>
  </React.StrictMode>,
);
