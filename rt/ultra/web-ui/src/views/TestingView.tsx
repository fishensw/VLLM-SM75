import React, { useEffect, useState } from 'react';
import { ShieldAlert } from 'lucide-react';
import { BenchLocalPanel } from '../components/BenchLocalPanel';
import { SpeedTestPanel } from '../components/SpeedTestPanel';
import { useApp } from '../state/AppContext';

const TestingView: React.FC = () => {
  const { isAdmin, testingTab } = useApp();
  const [hasVisitedSpeedTest, setHasVisitedSpeedTest] = useState(
    () => isAdmin && testingTab === 'speedtest',
  );

  useEffect(() => {
    if (!isAdmin) {
      setHasVisitedSpeedTest(false);
    } else if (testingTab === 'speedtest') {
      setHasVisitedSpeedTest(true);
    }
  }, [isAdmin, testingTab]);

  if (!isAdmin) {
    return (
      <div className="empty-state" style={{ padding: '72px 24px' }}>
        <ShieldAlert size={28} className="muted" />
        <div style={{ fontWeight: 600, color: 'var(--text-primary)' }}>需要管理员权限</div>
        <div className="secondary" style={{ maxWidth: 420 }}>
          模型能力评测（BenchLocal）与并发吞吐压测（LLM SpeedTest）涉及直接调度引擎与管理测速后端，仅对管理员账号开放。
        </div>
      </div>
    );
  }

  return (
    <div className="testing-shell" data-testid="testing-view">
      <div
        style={{
          display: testingTab === 'benchlocal' ? 'flex' : 'none',
          flex: 1,
          minHeight: 0,
          width: '100%',
          height: '100%',
          flexDirection: 'column',
        }}
        aria-hidden={testingTab !== 'benchlocal'}
      >
        <div className="testing-scroll">
          <BenchLocalPanel />
        </div>
      </div>
      {hasVisitedSpeedTest && (
        <div
          style={{
            display: testingTab === 'speedtest' ? 'flex' : 'none',
            flex: 1,
            minHeight: 0,
            width: '100%',
            height: '100%',
            flexDirection: 'column',
          }}
          aria-hidden={testingTab !== 'speedtest'}
        >
          <SpeedTestPanel />
        </div>
      )}
    </div>
  );
};

export default TestingView;
