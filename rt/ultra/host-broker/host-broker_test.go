//go:build linux

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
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
	c.Controller = "IP53_" + strings.Repeat("model-", 15)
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

func TestHandleRejectsUnixSocketPeerWithPipelinedHelloWithoutReset(t *testing.T) {
	tmpDir, err := os.MkdirTemp("", "hb-auth-unix-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(tmpDir)
	sockPath := filepath.Join(tmpDir, "control.sock")
	ln, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	b := newBroker(sampleConfig(), nil)
	b.authFunc = func(net.Conn) error {
		return errors.New("controller container or image does not match")
	}

	serverDone := make(chan struct{})
	go func() {
		defer close(serverDone)
		srv, aerr := ln.Accept()
		if aerr != nil {
			return
		}
		b.handle(srv)
	}()

	cli, err := net.Dial("unix", sockPath)
	if err != nil {
		t.Fatal(err)
	}
	defer cli.Close()
	_ = cli.SetDeadline(time.Now().Add(3 * time.Second))

	// Pipeline a "hello" frame before reading, matching sm75-console's broker_rpc().
	// Without CloseWrite + unread drain on the server, Linux AF_UNIX emits ECONNRESET.
	sendJSONLine(t, cli, map[string]any{"type": "hello", "id": "probe-1"})
	raw, err := bufio.NewReader(cli).ReadBytes('\n')
	if err != nil {
		t.Fatalf("expected structured fatal frame without ECONNRESET, got: %v", err)
	}
	var msg map[string]any
	if err := json.Unmarshal(raw, &msg); err != nil {
		t.Fatalf("invalid json fatal frame %q: %v", string(raw), err)
	}
	if msg["type"] != "fatal" || !strings.Contains(strings.ToLower(msg["error"].(string)), "does not match") {
		t.Fatalf("unexpected fatal frame: %+v", msg)
	}
	_ = cli.Close()
	<-serverDone
}

func sendJSONLine(t *testing.T, c net.Conn, payload map[string]any) {
	t.Helper()
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Write(append(raw, '\n')); err != nil {
		t.Fatal(err)
	}
}

func readJSONLine(t *testing.T, r *bufio.Reader) map[string]any {
	t.Helper()
	raw, err := r.ReadBytes('\n')
	if err != nil {
		t.Fatalf("read reply failed: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("invalid json reply %q: %v", string(raw), err)
	}
	return got
}

func TestPingAndPstateRespondFastWhileStartBlocksCommands(t *testing.T) {
	cfg := sampleConfig()
	tmpRoot, err := os.MkdirTemp("", "hb-fast-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(tmpRoot) })
	cfg.Root = tmpRoot
	if err := os.Mkdir(filepath.Join(cfg.Root, "jobs"), 0700); err != nil {
		t.Fatal(err)
	}
	createEntered := make(chan struct{})
	var enterOnce sync.Once
	d := &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/images/"):
			return result(200, `{"Config":{"Labels":{"io.sm75.benchlocal.execution":"ondemand-v1","io.vllm-sm75.engine":"sm75-rt","io.vllm-sm75.python-vllm-free":"true"}}}`), nil
		case r.Method == "GET":
			return result(404, ""), nil
		case r.URL.Path == "/containers/create":
			enterOnce.Do(func() { close(createEntered) })
			<-r.Context().Done()
			return nil, context.Canceled
		default:
			return result(204, ""), nil
		}
	})}}

	b := newBroker(cfg, d)
	b.authFunc = func(net.Conn) error { return nil }
	b.pstateProbe = func() PstateStatus {
		return PstateStatus{Available: true, Healthy: true, Mode: "active", Updated: time.Now().Unix()}
	}

	serverConn, clientConn := net.Pipe()
	handleDone := make(chan struct{})
	go func() {
		defer close(handleDone)
		b.handle(serverConn)
	}()

	reader := bufio.NewReader(clientConn)
	runID := randomID()
	sendJSONLine(t, clientConn, map[string]any{"type": "start", "id": "s:1", "runId": runID, "role": "cli-40"})

	select {
	case <-createEntered:
	case <-time.After(2 * time.Second):
		t.Fatal("start did not reach blocking Docker create")
	}

	// While `start` is blocking the single `commands` goroutine, `ping` and `pstate-status`
	// must bypass `commands` and reply in well under 50ms.
	t0 := time.Now()
	sendJSONLine(t, clientConn, map[string]any{"type": "ping", "id": "p:fast"})
	pingReply := readJSONLine(t, reader)
	pingElapsed := time.Since(t0)
	if pingReply["id"] != "p:fast" || pingReply["error"] != nil {
		t.Fatalf("unexpected ping reply while start blocked: %+v", pingReply)
	}
	if pingElapsed >= 50*time.Millisecond {
		t.Fatalf("ping took %v while start blocked commands (expected <50ms)", pingElapsed)
	}

	t1 := time.Now()
	sendJSONLine(t, clientConn, map[string]any{"type": "pstate-status", "id": "ps:fast"})
	psReply := readJSONLine(t, reader)
	psElapsed := time.Since(t1)
	if psReply["id"] != "ps:fast" || psReply["error"] != nil {
		t.Fatalf("unexpected pstate-status reply while start blocked: %+v", psReply)
	}
	if psElapsed >= 50*time.Millisecond {
		t.Fatalf("pstate-status took %v while start blocked commands (expected <50ms)", psElapsed)
	}

	// Cleanly cancel the blocked start via stop and drain replies.
	sendJSONLine(t, clientConn, map[string]any{"type": "stop", "id": "st:1", "runId": runID})
	_ = clientConn.Close()
	select {
	case <-handleDone:
	case <-time.After(3 * time.Second):
		t.Fatal("handle did not exit after client close")
	}
}

func TestModelFramesRefreshLastPing(t *testing.T) {
	cfg := sampleConfig()
	cfg.Root = t.TempDir()
	b := newBroker(cfg, nil)
	b.authFunc = func(net.Conn) error { return nil }

	a, c := net.Pipe()
	defer c.Close()
	w := wire(a)
	defer w.close()

	b.mu.Lock()
	b.control = w
	stale := time.Now().Add(-40 * time.Second)
	b.lastPing = stale
	b.mu.Unlock()

	// Direct command() call with model-head / model-data / model-end must refresh lastPing.
	jobID := randomID()
	for _, typ := range []string{"model-head", "model-data", "model-end"} {
		b.mu.Lock()
		b.lastPing = stale
		b.mu.Unlock()
		if err := b.command(w, frame(map[string]any{"type": typ, "id": "m:1", "jobId": jobID})); err != nil {
			t.Fatalf("%s failed: %v", typ, err)
		}
		b.mu.Lock()
		got := b.lastPing
		b.mu.Unlock()
		if !got.After(stale.Add(30 * time.Second)) {
			t.Fatalf("%s did not refresh b.lastPing (got %v, stale %v)", typ, got, stale)
		}
	}

	// Also verify inside handle()'s w.read() loop.
	b2 := newBroker(cfg, nil)
	b2.authFunc = func(net.Conn) error { return nil }
	sConn, cConn := net.Pipe()
	done := make(chan struct{})
	go func() {
		defer close(done)
		b2.handle(sConn)
	}()
	// Wait until b2.control is registered.
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		b2.mu.Lock()
		hasCtrl := b2.control != nil
		b2.mu.Unlock()
		if hasCtrl {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	b2.mu.Lock()
	b2.lastPing = stale
	b2.mu.Unlock()

	sendJSONLine(t, cConn, map[string]any{"type": "model-data", "id": "m:2", "jobId": jobID, "data": "aGVsbG8="})
	// Follow with ping to synchronize that model-data was processed.
	sendJSONLine(t, cConn, map[string]any{"type": "pstate-status", "id": "ps:sync"})
	_ = readJSONLine(t, bufio.NewReader(cConn))

	b2.mu.Lock()
	refreshed := b2.lastPing
	b2.mu.Unlock()
	if !refreshed.After(stale.Add(30 * time.Second)) {
		t.Fatalf("handle() w.read() did not refresh b.lastPing on model-data")
	}
	_ = cConn.Close()
	<-done
}

func TestConcurrentReadOnlyHelloAndPstateWhileControlActive(t *testing.T) {
	if defaultPureRTExecutorImage != "vllm-sm75-rt:v0.2.2-ultra" {
		t.Fatalf("unexpected defaultPureRTExecutorImage: %s", defaultPureRTExecutorImage)
	}
	cfg := sampleConfig()
	cfg.Root = t.TempDir()
	d := &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		return result(200, `{"Config":{"Labels":{"io.sm75.benchlocal.execution":"ondemand-v1","io.vllm-sm75.engine":"sm75-rt","io.vllm-sm75.python-vllm-free":"true"}}}`), nil
	})}}
	b := newBroker(cfg, d)
	b.authFunc = func(net.Conn) error { return nil }
	b.pstateProbe = func() PstateStatus {
		return PstateStatus{Available: true, Healthy: true, Mode: "idle", Updated: time.Now().Unix()}
	}

	// Establish primary active control connection.
	pServer, pClient := net.Pipe()
	pDone := make(chan struct{})
	go func() {
		defer close(pDone)
		b.handle(pServer)
	}()
	pReader := bufio.NewReader(pClient)
	sendJSONLine(t, pClient, map[string]any{"type": "hello", "id": "h:primary"})
	pHello := readJSONLine(t, pReader)
	if pHello["error"] != nil {
		t.Fatalf("primary hello failed: %+v", pHello)
	}
	pVal := pHello["value"].(map[string]any)
	if pVal["protocolVersion"] != float64(2) || pVal["brokerVersion"] != "v0.2.2" {
		t.Fatalf("missing protocol/broker version in hello: %+v", pVal)
	}
	bound := pVal["boundContainer"].(map[string]any)
	if bound["controller"] != cfg.Controller || bound["image"] != cfg.Image {
		t.Fatalf("unexpected boundContainer info: %+v", bound)
	}

	// While primary control is held, concurrent secondary read-only hello & pstate-status probes must succeed.
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sSrv, sCli := net.Pipe()
			sDone := make(chan struct{})
			go func() {
				defer close(sDone)
				b.handle(sSrv)
			}()
			sr := bufio.NewReader(sCli)
			sendJSONLine(t, sCli, map[string]any{"type": "hello", "id": "h:probe"})
			hResp := readJSONLine(t, sr)
			if hResp["error"] != nil {
				errs <- context.DeadlineExceeded
			}
			hVal := hResp["value"].(map[string]any)
			if hVal["protocolVersion"] != float64(2) || hVal["brokerVersion"] != "v0.2.2" || hVal["connected"] != true {
				errs <- context.Canceled
			}
			sendJSONLine(t, sCli, map[string]any{"type": "pstate-status", "id": "ps:probe"})
			psResp := readJSONLine(t, sr)
			if psResp["error"] != nil || psResp["value"].(map[string]any)["mode"] != "idle" {
				errs <- context.Canceled
			}
			_ = sCli.Close()
			<-sDone
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent secondary probe failed: %v", err)
	}

	// Verify primary control connection is completely undisturbed.
	sendJSONLine(t, pClient, map[string]any{"type": "ping", "id": "p:after"})
	after := readJSONLine(t, pReader)
	if after["id"] != "p:after" || after["error"] != nil {
		t.Fatalf("primary control disturbed after concurrent probes: %+v", after)
	}
	_ = pClient.Close()
	<-pDone
}

func TestCancelRouteForwardsWithoutTeardownAndSecondaryCancelRun(t *testing.T) {
	cfg := sampleConfig()
	cfg.Root = t.TempDir()
	if err := os.Mkdir(filepath.Join(cfg.Root, "jobs"), 0700); err != nil {
		t.Fatal(err)
	}
	d := &Docker{&http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		return result(404, ""), nil
	})}}
	b := newBroker(cfg, d)
	b.authFunc = func(net.Conn) error { return nil }

	pSrv, pCli := net.Pipe()
	pDone := make(chan struct{})
	go func() {
		defer close(pDone)
		b.handle(pSrv)
	}()
	pReader := bufio.NewReader(pCli)
	sendJSONLine(t, pCli, map[string]any{"type": "ping", "id": "p:init"})
	_ = readJSONLine(t, pReader)

	// Attach a mock active Job + worker wire with an in-flight scenario call (`pending != ""`).
	wBrokerSide, wWorkerSide := net.Pipe()
	defer wWorkerSide.Close()
	workerWire := wire(wBrokerSide)
	defer workerWire.close()

	runID := randomID()
	jobDir := filepath.Join(cfg.Root, "jobs", randomID())
	if err := os.Mkdir(jobDir, 0700); err != nil {
		t.Fatal(err)
	}
	_, cancel := context.WithCancel(context.Background())
	b.mu.Lock()
	j := &Job{
		ID:          randomID(),
		RunID:       runID,
		Role:        "cli-40",
		Dir:         jobDir,
		owner:       b.control,
		worker:      workerWire,
		pending:     "call:scenario-1",
		cancelCalls: map[string]*Wire{},
		models:      map[string]bool{},
		cancel:      cancel,
		started:     time.Now(),
	}
	b.active = j
	b.mu.Unlock()

	// Forward `/cancel` while `j.pending` is busy; worker receives call and container stays active.
	if !validateControl(frame(map[string]any{"type": "call", "id": "c:1", "runId": runID, "route": "/cancel", "body": map[string]any{}})) {
		t.Fatal("valid /cancel call frame rejected")
	}
	sendJSONLine(t, pCli, map[string]any{"type": "call", "id": "c:1", "runId": runID, "route": "/cancel", "body": map[string]any{"scenarioId": "S-1"}})
	workerFrame := readJSONLine(t, bufio.NewReader(wWorkerSide))
	if workerFrame["type"] != "call" || workerFrame["route"] != "/cancel" || workerFrame["id"] != "c:1" {
		t.Fatalf("worker did not receive /cancel call: %+v", workerFrame)
	}
	b.mu.Lock()
	stillActive := b.active == j && !j.stopping && j.pending == "call:scenario-1"
	b.mu.Unlock()
	if !stillActive {
		t.Fatal("/cancel unexpectedly tore down container or clobbered j.pending")
	}

	// Drain asynchronous cancellation notices written to primary pipe while secondary cancel-run runs.
	pDrainDone := make(chan struct{})
	go func() {
		defer close(pDrainDone)
		for {
			if _, err := pReader.ReadBytes('\n'); err != nil {
				return
			}
		}
	}()

	// Out-of-band `cancel-run` from a secondary connection must cleanly stop matching runId.
	cSrv, cCli := net.Pipe()
	cDone := make(chan struct{})
	go func() {
		defer close(cDone)
		b.handle(cSrv)
	}()
	sendJSONLine(t, cCli, map[string]any{"type": "cancel-run", "id": "cr:1", "runId": runID})
	cancelReply := readJSONLine(t, bufio.NewReader(cCli))
	if cancelReply["error"] != nil {
		t.Fatalf("secondary cancel-run failed: %+v", cancelReply)
	}
	cVal := cancelReply["value"].(map[string]any)
	if cVal["stopped"] != true || cVal["cancelled"] != true {
		t.Fatalf("unexpected cancel-run reply: %+v", cVal)
	}
	b.mu.Lock()
	cleared := b.active == nil
	b.mu.Unlock()
	if !cleared {
		t.Fatal("active job was not cleared after secondary cancel-run")
	}

	_ = cCli.Close()
	<-cDone
	_ = pCli.Close()
	<-pDone
	<-pDrainDone
}
