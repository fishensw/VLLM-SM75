//go:build linux

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func result(status int, s string) *http.Response {
	return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(s)), Header: http.Header{}}
}
func sampleConfig() Config {
	return Config{Controller: "test-ultra", Image: "sha256:" + strings.Repeat("a", 64), Root: runtimeRoot("test-ultra")}
}
func TestConfigRejectsUntrustedTargets(t *testing.T) {
	valid := sampleConfig()
	if e := validateConfig(valid); e != nil {
		t.Fatal(e)
	}
	for _, change := range []func(*Config){func(c *Config) { c.Image = "example:latest" }, func(c *Config) { c.Controller = "../other" }, func(c *Config) { c.Root = "/" }, func(c *Config) { c.Root = "/run/sm75-benchlocal/test/../escape" }} {
		c := valid
		change(&c)
		if validateConfig(c) == nil {
			t.Fatal("unsafe configuration accepted")
		}
	}
}
func TestContainerSpecCannotExposeProduction(t *testing.T) {
	b := newBroker(sampleConfig(), nil)
	j := &Job{ID: randomID(), RunID: randomID(), Role: "cli-40", Token: "job-only", Dir: filepath.Join(b.cfg.Root, "jobs", "fixture")}
	s := b.spec(j)
	h := s["HostConfig"].(map[string]any)
	if s["Image"] != b.cfg.Image || h["NetworkMode"] != "none" || h["Runtime"] != "runc" || h["ReadonlyRootfs"] != true || h["AutoRemove"] != true {
		t.Fatal("unsafe isolation flags")
	}
	for _, name := range []string{"Privileged", "PidMode", "Devices", "DeviceRequests", "VolumesFrom", "MaskedPaths", "ReadonlyPaths"} {
		if _, ok := h[name]; ok {
			t.Fatalf("unexpected override: %s", name)
		}
	}
	binds := h["Binds"].([]string)
	if len(binds) != 1 || !strings.HasSuffix(binds[0], "/worker.sock:/run/sm75-job.sock:ro") {
		t.Fatal(binds)
	}
	caps := h["CapAdd"].([]string)
	if strings.Join(caps, ",") != "SETUID,SETGID,KILL" {
		t.Fatal(caps)
	}
	if strings.Join(h["SecurityOpt"].([]string), ",") != "no-new-privileges" {
		t.Fatal("default security changed")
	}
	if h["Memory"] != int64(4)<<30 || h["PidsLimit"] != 512 {
		t.Fatal("limits missing")
	}
}
func TestProtocolRejectsArbitraryFieldsAndRoles(t *testing.T) {
	b := newBroker(sampleConfig(), nil)
	for _, f := range []Frame{frame(map[string]any{"type": "start", "id": "r:1", "runId": randomID(), "role": "cli-40", "mount": "/:/host"}), frame(map[string]any{"type": "start", "id": "r:2", "runId": randomID(), "role": "shell"}), frame(map[string]any{"type": "call", "id": "r:3", "runId": randomID(), "route": "/exec", "body": map[string]string{}})} {
		a, c := net.Pipe()
		w := wire(a)
		done := make(chan error, 1)
		go func() { done <- b.command(w, f) }()
		r := bufio.NewReader(c)
		raw, e := r.ReadBytes('\n')
		if e != nil {
			t.Fatal(e)
		}
		var got map[string]any
		if json.Unmarshal(raw, &got) != nil || got["error"] == nil {
			t.Fatalf("request was not rejected: %s", raw)
		}
		if e = <-done; e != nil {
			t.Fatal(e)
		}
		w.close()
		c.Close()
	}
}
func TestCleanupCannotDeleteAnUnrelatedContainer(t *testing.T) {
	count := 0
	d := &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		count++
		if r.Method != "GET" {
			t.Fatal("delete was attempted")
		}
		return result(200, `{"Id":"unrelated","Config":{"Labels":{}}}`), nil
	})}}
	b := newBroker(sampleConfig(), d)
	if b.removeOwned() == nil || count != 1 {
		t.Fatal("unrelated container was not protected")
	}
}
func TestCleanupDeletesOnlyOwnedContainer(t *testing.T) {
	b := newBroker(sampleConfig(), nil)
	var methods []string
	b.d = &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		methods = append(methods, r.Method+" "+r.URL.Path)
		if r.Method == "GET" && r.URL.Path == "/containers/owned-id/json" {
			return result(404, ""), nil
		}
		if r.Method == "GET" {
			raw, _ := json.Marshal(map[string]any{"Id": "owned-id", "Config": map[string]any{"Labels": map[string]string{labelOwner: b.owner, "io.sm75.benchlocal.kind": "temporary-job"}}})
			return result(200, string(raw)), nil
		}
		if r.URL.Path != "/containers/owned-id" || r.URL.Query().Get("force") != "true" {
			t.Fatal("unexpected delete target")
		}
		return result(204, ""), nil
	})}}
	if e := b.removeOwned(); e != nil {
		t.Fatal(e)
	}
	if len(methods) != 3 {
		t.Fatal(methods)
	}
}

func TestCleanupWaitsForAutoRemoval(t *testing.T) {
	b := newBroker(sampleConfig(), nil)
	data, _ := json.Marshal(map[string]any{"Id": "owned-id", "Config": map[string]any{"Labels": map[string]string{labelOwner: b.owner, "io.sm75.benchlocal.kind": "temporary-job"}}})
	deleted, polls := false, 0
	b.d = &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		if r.Method == "DELETE" {
			if deleted || r.URL.Path != "/containers/owned-id" {
				t.Fatal(r.URL)
			}
			deleted = true
			return result(409, `{"message":"removal already in progress"}`), nil
		}
		if deleted {
			if r.URL.Path != "/containers/owned-id/json" {
				t.Fatal(r.URL)
			}
			polls++
			if polls == 3 {
				return result(404, ""), nil
			}
		}
		return result(200, string(data)), nil
	})}}
	if err := b.removeOwned(); err != nil || polls != 3 {
		t.Fatalf("polls=%d err=%v", polls, err)
	}
}

func TestRemovalConfirmationTimesOut(t *testing.T) {
	d := &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) { return result(200, `{"Id":"present"}`), nil })}}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if d.waitRemoved(ctx, "present") == nil {
		t.Fatal("confirmed an existing container")
	}
}
func TestStopInterruptsPendingCreate(t *testing.T) {
	cfg := sampleConfig()
	cfg.Root = t.TempDir()
	if e := os.Mkdir(filepath.Join(cfg.Root, "jobs"), 0700); e != nil {
		t.Fatal(e)
	}
	started := make(chan struct{})
	var once sync.Once
	d := &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/images/"):
			return result(200, `{"Config":{"Labels":{"io.sm75.benchlocal.execution":"ondemand-v1"}}}`), nil
		case r.Method == "GET":
			return result(404, ""), nil
		case r.URL.Path == "/containers/create":
			once.Do(func() { close(started) })
			<-r.Context().Done()
			return nil, context.Canceled
		default:
			t.Fatal("unexpected Docker operation")
			return nil, context.Canceled
		}
	})}}
	b := newBroker(cfg, d)
	a, c := net.Pipe()
	defer c.Close()
	w := wire(a)
	defer w.close()
	b.control = w
	run := randomID()
	done := make(chan error, 1)
	go func() { _, e := b.start(w, run, "cli-40"); done <- e }()
	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("creation did not start")
	}
	stopped := make(chan error, 1)
	go func() { stopped <- b.stop(w, run, true) }()
	select {
	case e := <-done:
		if e == nil {
			t.Fatal("cancelled creation succeeded")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("cancel failed to interrupt creation")
	}
	if e := <-stopped; e != nil {
		t.Fatal(e)
	}
	if b.active != nil {
		t.Fatal("active task survived cancellation")
	}
}
func TestNamespaceIdentityNeedsFullContainerID(t *testing.T) {
	if belongs(os.Getpid(), "") || belongs(os.Getpid(), "docker") || belongs(os.Getpid(), strings.Repeat("f", 64)) {
		t.Fatal("unrelated process accepted")
	}
}

func TestInvalidFramesAreRejectedBeforeQueueing(t *testing.T) {
	for _, v := range []map[string]any{{"type": "hello", "id": "r:1", "data": strings.Repeat("x", 8192)}, {"type": "call", "id": "r:2", "runId": randomID(), "route": "/verify-answer", "body": map[string]string{"answer": strings.Repeat("x", 3<<20)}}, {"type": "start", "id": "r:3", "runId": randomID(), "role": "cli-40", "image": "untrusted"}} {
		if validateControl(frame(v)) {
			t.Fatal("unsafe frame accepted")
		}
	}
	if !validateControl(frame(map[string]any{"type": "start", "id": "r:4", "runId": randomID(), "role": "cli-40"})) {
		t.Fatal("valid start rejected")
	}
}

func TestCrashCleanupOnlyRemovesOwnedTaskDirectories(t *testing.T) {
	c := sampleConfig()
	c.Root = t.TempDir()
	root := filepath.Join(c.Root, "jobs")
	if e := os.Mkdir(root, 0700); e != nil {
		t.Fatal(e)
	}
	stale := filepath.Join(root, randomID())
	os.Mkdir(stale, 0700)
	os.WriteFile(filepath.Join(stale, "socket-marker"), []byte("fixture"), 0600)
	keep := filepath.Join(root, "unrelated")
	os.Mkdir(keep, 0700)
	b := newBroker(c, nil)
	if e := b.cleanJobDirs(); e != nil {
		t.Fatal(e)
	}
	if _, e := os.Stat(stale); !os.IsNotExist(e) {
		t.Fatal("stale task survived")
	}
	if _, e := os.Stat(keep); e != nil {
		t.Fatal("unrelated data removed")
	}
	outside := t.TempDir()
	marker := filepath.Join(outside, "keep")
	os.WriteFile(marker, []byte("keep"), 0600)
	os.Symlink(outside, filepath.Join(root, randomID()))
	if b.cleanJobDirs() == nil {
		t.Fatal("symlink task accepted")
	}
	if _, e := os.Stat(marker); e != nil {
		t.Fatal("cleanup followed symlink")
	}
}

func TestLongControllerNamesFitUnixSocketLimit(t *testing.T) {
	c := sampleConfig()
	c.Controller = "SM75_" + strings.Repeat("model-", 15)
	c.Root = runtimeRoot(c.Controller)
	if e := validateConfig(c); e != nil {
		t.Fatal(e)
	}
	p := filepath.Join(c.Root, "jobs", randomID(), "worker.sock")
	if len(p) >= 108 {
		t.Fatalf("Unix socket path too long: %d", len(p))
	}
}

func TestExecutorImageOverrideAndPureRTDefaults(t *testing.T) {
	// Default pure-RT Ultra image reference & env override.
	t.Setenv("SM75_BENCH_EXECUTOR_IMAGE", "")
	if got := defaultExecutorImageRef(); got != defaultPureRTExecutorImage {
		t.Fatalf("expected default %q, got %q", defaultPureRTExecutorImage, got)
	}
	t.Setenv("SM75_BENCH_EXECUTOR_IMAGE", "vllm-sm75-rt:v0.2.0-ultra-custom")
	if got := defaultExecutorImageRef(); got != "vllm-sm75-rt:v0.2.0-ultra-custom" {
		t.Fatalf("expected env override, got %q", got)
	}

	// Default ExecutorImage falls back to Controller Image.
	base := sampleConfig()
	if base.executorImage() != base.Image || base.executorImageSource() != "image" {
		t.Fatalf("unexpected default executorImage: %s (%s)", base.executorImage(), base.executorImageSource())
	}

	// Explicit pinned ExecutorImage is accepted and used for container spec & checkImage.
	override := sampleConfig()
	override.ExecutorImage = "sha256:" + strings.Repeat("b", 64)
	if err := validateConfig(override); err != nil {
		t.Fatalf("valid executorImage rejected: %v", err)
	}
	if override.executorImage() != override.ExecutorImage || override.executorImageSource() != "executorImage" {
		t.Fatalf("override not applied: %s (%s)", override.executorImage(), override.executorImageSource())
	}

	var inspectedPath string
	d := &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		inspectedPath = r.URL.Path
		return result(200, `{"Config":{"Labels":{"io.sm75.benchlocal.execution":"ondemand-v1","io.vllm-sm75.engine":"sm75-rt","io.vllm-sm75.python-vllm-free":"true"}}}`), nil
	})}}
	b := newBroker(override, d)
	if err := b.checkImage(context.Background()); err != nil {
		t.Fatalf("checkImage failed: %v", err)
	}
	if !strings.Contains(inspectedPath, override.ExecutorImage) {
		t.Fatalf("checkImage did not inspect executorImage: %s", inspectedPath)
	}
	j := &Job{ID: randomID(), RunID: randomID(), Role: "hermesagent-20", Token: "tok", Dir: filepath.Join(b.cfg.Root, "jobs", "x")}
	spec := b.spec(j)
	if spec["Image"] != override.ExecutorImage {
		t.Fatalf("spec Image mismatch: got %v, want %s", spec["Image"], override.ExecutorImage)
	}
	envList := spec["Env"].([]string)
	foundRuntime := false
	for _, entry := range envList {
		if entry == "SM75_BENCHLOCAL_RUNTIME=sm75-rt" {
			foundRuntime = true
			break
		}
	}
	if !foundRuntime {
		t.Fatalf("missing pure-RT runtime env in container spec: %v", envList)
	}

	// Untrusted ExecutorImage tag must be rejected.
	bad := sampleConfig()
	bad.ExecutorImage = "vllm-sm75-rt:latest"
	if validateConfig(bad) == nil {
		t.Fatal("unpinned executorImage tag was accepted")
	}
}

func TestPstateStatusProbeHealthyIdleStaleAndMissing(t *testing.T) {
	now := time.Unix(1734795200, 0)
	dir := t.TempDir()
	stateFile := filepath.Join(dir, "pstate-state.json")
	missingPid := filepath.Join(dir, "missing.pid")

	// Missing state file degrades gracefully.
	miss := probePstateStatus(stateFile, missingPid, now)
	if miss.Available || miss.Healthy || miss.Mode != "unknown" {
		t.Fatalf("unexpected missing pstate status: %+v", miss)
	}

	// Healthy idle (P8) state.
	if err := os.WriteFile(stateFile, []byte(`{"mode":"idle","idle_timeout":60,"idle_remaining":0,"util":0,"updated":1734795190}`), 0600); err != nil {
		t.Fatal(err)
	}
	idle := probePstateStatus(stateFile, missingPid, now)
	if !idle.Available || !idle.Healthy || idle.Mode != "idle" || idle.StaleSeconds != 10 {
		t.Fatalf("unexpected idle pstate status: %+v", idle)
	}

	// Healthy active state.
	if err := os.WriteFile(stateFile, []byte(`{"mode":"active","idle_timeout":60,"idle_remaining":45,"util":82,"updated":1734795195}`), 0600); err != nil {
		t.Fatal(err)
	}
	active := probePstateStatus(stateFile, missingPid, now)
	if !active.Available || !active.Healthy || active.Mode != "active" || active.GPUUtil != 82 || active.IdleRemaining != 45 {
		t.Fatalf("unexpected active pstate status: %+v", active)
	}

	// Stale state (>60s old) is marked available=true, healthy=false.
	if err := os.WriteFile(stateFile, []byte(`{"mode":"idle","idle_timeout":60,"idle_remaining":0,"util":0,"updated":1734795000}`), 0600); err != nil {
		t.Fatal(err)
	}
	stale := probePstateStatus(stateFile, missingPid, now)
	if !stale.Available || stale.Healthy || stale.Reason != "pstate state stale" {
		t.Fatalf("unexpected stale pstate status: %+v", stale)
	}

	// Malformed JSON degrades gracefully.
	if err := os.WriteFile(stateFile, []byte(`{not-json`), 0600); err != nil {
		t.Fatal(err)
	}
	bad := probePstateStatus(stateFile, missingPid, now)
	if bad.Available || bad.Healthy || bad.Mode != "unknown" {
		t.Fatalf("unexpected malformed pstate status: %+v", bad)
	}

	// Config path validation rejects relative or traversal pstate paths.
	c := sampleConfig()
	c.PstateStatePath = "relative/pstate.json"
	if validateConfig(c) == nil {
		t.Fatal("relative pstateStatePath accepted")
	}
	c = sampleConfig()
	c.PstatePidPath = "/tmp/../etc/passwd"
	if validateConfig(c) == nil {
		t.Fatal("traversal pstatePidPath accepted")
	}
}

func TestHelloPingAndPstateStatusCommandExposure(t *testing.T) {
	cfg := sampleConfig()
	cfg.ExecutorImage = "sha256:" + strings.Repeat("c", 64)
	cfg.Root = t.TempDir()
	d := &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		return result(200, `{"Config":{"Labels":{"io.sm75.benchlocal.execution":"ondemand-v1","io.vllm-sm75.engine":"sm75-rt","io.vllm-sm75.python-vllm-free":"true"}}}`), nil
	})}}
	b := newBroker(cfg, d)
	b.pstateProbe = func() PstateStatus {
		return PstateStatus{
			Available:     true,
			Healthy:       true,
			DaemonRunning: true,
			Mode:          "idle",
			IdleTimeout:   60,
			IdleRemaining: 0,
			GPUUtil:       0,
			Updated:       time.Now().Unix(),
		}
	}

	if !validateControl(frame(map[string]any{"type": "pstate-status", "id": "p:1"})) {
		t.Fatal("valid pstate-status rejected")
	}
	if validateControl(frame(map[string]any{"type": "pstate-status", "id": "p:2", "extra": true})) {
		t.Fatal("pstate-status with unknown field accepted")
	}

	callCmd := func(req map[string]any) map[string]any {
		t.Helper()
		a, c := net.Pipe()
		w := wire(a)
		defer w.close()
		defer c.Close()
		done := make(chan error, 1)
		go func() { done <- b.command(w, frame(req)) }()
		raw, err := bufio.NewReader(c).ReadBytes('\n')
		if err != nil {
			t.Fatal(err)
		}
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		var got map[string]any
		if err := json.Unmarshal(raw, &got); err != nil {
			t.Fatal(err)
		}
		return got
	}

	hello := callCmd(map[string]any{"type": "hello", "id": "h:1"})
	if hello["error"] != nil {
		t.Fatalf("hello failed: %v", hello["error"])
	}
	val := hello["value"].(map[string]any)
	if val["executorImage"] != cfg.ExecutorImage || val["runtime"] != "sm75-rt" || val["pureRTImage"] != true {
		t.Fatalf("unexpected hello payload: %+v", val)
	}
	ps := val["pstate"].(map[string]any)
	if ps["mode"] != "idle" || ps["healthy"] != true {
		t.Fatalf("unexpected hello pstate: %+v", ps)
	}

	psReply := callCmd(map[string]any{"type": "pstate-status", "id": "p:3"})
	psVal := psReply["value"].(map[string]any)
	if psVal["mode"] != "idle" || psVal["healthy"] != true {
		t.Fatalf("unexpected pstate-status reply: %+v", psVal)
	}

	// Verify status.json contains executorImage, runtime, and pstate visibility.
	rawStatus, err := os.ReadFile(filepath.Join(cfg.Root, "status.json"))
	if err != nil {
		t.Fatal(err)
	}
	var statusDoc map[string]any
	if err := json.Unmarshal(rawStatus, &statusDoc); err != nil {
		t.Fatal(err)
	}
	if statusDoc["executorImage"] != cfg.ExecutorImage || statusDoc["runtime"] != "sm75-rt" {
		t.Fatalf("status.json missing pure-RT fields: %+v", statusDoc)
	}
	statusPs := statusDoc["pstate"].(map[string]any)
	if statusPs["mode"] != "idle" || statusPs["healthy"] != true {
		t.Fatalf("status.json missing pstate visibility: %+v", statusPs)
	}
}

func TestConcurrentStatusWatchAndCommandsRaceFree(t *testing.T) {
	cfg := sampleConfig()
	cfg.Root = t.TempDir()
	b := newBroker(cfg, nil)
	b.pstateProbe = func() PstateStatus {
		return PstateStatus{Available: true, Healthy: true, Mode: "active", Updated: time.Now().Unix()}
	}

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				b.writeStatus()
				_ = b.refreshPstate()
				a, c := net.Pipe()
				w := wire(a)
				done := make(chan error, 1)
				go func() {
					done <- b.command(w, frame(map[string]any{"type": "pstate-status", "id": "r:race"}))
				}()
				_, _ = bufio.NewReader(c).ReadBytes('\n')
				_ = <-done
				w.close()
				c.Close()
			}
		}(i)
	}
	wg.Wait()
}

func TestHandleRejectsUnauthenticatedPeerWithFatalFrame(t *testing.T) {
	b := newBroker(sampleConfig(), nil)
	a, c := net.Pipe()
	done := make(chan struct{})
	go func() {
		defer close(done)
		b.handle(a)
	}()
	raw, err := bufio.NewReader(c).ReadBytes('\n')
	if err != nil {
		t.Fatalf("expected structured fatal frame before close, got read error: %v", err)
	}
	var msg map[string]any
	if err := json.Unmarshal(raw, &msg); err != nil {
		t.Fatalf("invalid json fatal frame %q: %v", string(raw), err)
	}
	if msg["type"] != "fatal" || !strings.Contains(strings.ToLower(msg["error"].(string)), "re-bind") {
		t.Fatalf("unexpected fatal frame: %+v", msg)
	}
	_ = c.Close()
	<-done
}
